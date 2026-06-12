"""
EmbeddingClient — HTTP client for the OpenAI-compatible /v1/embeddings endpoint.

Adapted from SpindL `memory/embedding_client.py`, with one
addition: `readiness_check()`, which POSTs a real embedding instead
of just curling /health.

WHY readiness ≠ liveness (lesson learned the hard way):
    llama-server's /health returns {"status":"ok"} even when it booted in CHAT
    mode (wrong `--embedding` singular flag). Only a real /v1/embeddings POST
    distinguishes embed-mode from chat-mode — chat-mode returns HTTP 501
    `not_supported_error`. The correct launch flag is `--embeddings` (PLURAL).

The embed server returns L2-NORMALIZED vectors (norm 1.0) for
snowflake-arctic-embed-l-v2.0 → cosine == dot product; do NOT re-normalize.
Expected dimension: 1024 (bert.embedding_length).

The `model` field in requests is informational for llama.cpp (ignored — serves
whatever is loaded) but USED by real OpenAI-compatible servers (OpenAI, vLLM),
so it's now configurable.

PORTABILITY: the expected dimension is no longer a hard-coded module
constant — it's passed in per client (`expected_dim`, from config.embed_dim) so
the readiness check adapts to whatever model the configured endpoint serves. The
module-level EXPECTED_DIM remains only as the default (the SpindL-shared arctic
model's 1024).
"""

import logging
from typing import Optional

import requests

logger = logging.getLogger(__name__)

EXPECTED_DIM = 1024  # default — snowflake-arctic-embed-l-v2.0; overridable per client


class EmbeddingError(Exception):
    """Raised when an embedding operation fails."""

    pass


class EmbeddingClient:
    """HTTP client for embedding text via the /v1/embeddings endpoint."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 10.0,
        model: str = "default",
        expected_dim: int = EXPECTED_DIM,
    ):
        """
        Args:
            base_url: Base URL of the embedding server (e.g. "http://127.0.0.1:5559").
                      Trailing slash is stripped.
            timeout: HTTP request timeout in seconds.
            model: Model name sent in requests. Informational for llama.cpp; USED by
                   real OpenAI-compatible servers (set it to the served model).
            expected_dim: Dimension readiness_check() asserts. Pass config.embed_dim
                   so a model swap adapts instead of failing on the hard-coded 1024.
        """
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._model = model
        self._expected_dim = expected_dim
        self._endpoint = f"{self._base_url}/v1/embeddings"

    def embed(self, text: str) -> list[float]:
        """Embed a single text string. Returns the embedding vector."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed multiple texts in a single request. Order matches input.

        Raises:
            EmbeddingError: on connection failure, timeout, HTTP error, or
                            unexpected response shape.
        """
        if not texts:
            return []

        payload = {"input": texts, "model": self._model}

        try:
            resp = requests.post(self._endpoint, json=payload, timeout=self._timeout)
            resp.raise_for_status()
        except requests.ConnectionError as e:
            raise EmbeddingError(
                f"Cannot connect to embedding server at {self._base_url}. "
                f"Is it running (with the `--embeddings` flag)? Error: {e}"
            ) from e
        except requests.Timeout as e:
            raise EmbeddingError(
                f"Embedding request timed out after {self._timeout}s."
            ) from e
        except requests.HTTPError as e:
            # HTTP 501 here = server booted in chat mode (wrong/missing --embeddings).
            raise EmbeddingError(
                f"Embedding server returned HTTP {resp.status_code}: {resp.text}"
            ) from e

        data = resp.json()
        try:
            items = sorted(data["data"], key=lambda x: x["index"])
            vectors = [item["embedding"] for item in items]
        except (KeyError, TypeError) as e:
            raise EmbeddingError(
                f"Unexpected response format from embedding server: {e}"
            ) from e

        if len(vectors) != len(texts):
            raise EmbeddingError(
                f"Expected {len(texts)} embeddings, got {len(vectors)}"
            )
        return vectors

    def health_check(self) -> bool:
        """
        LIVENESS only — does the server respond on /health?

        WARNING: returns True even if the server is in chat mode and cannot
        embed. Use readiness_check() before trusting the embed path.
        """
        try:
            resp = requests.get(f"{self._base_url}/health", timeout=self._timeout)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def readiness_check(self) -> tuple[bool, str]:
        """
        READINESS — POST a real embedding and confirm a sane vector comes back.

        This is the check that distinguishes embed-mode from chat-mode and from
        a model that returns the wrong dimension.

        Returns:
            (ok, detail). ok=True only if a non-empty vector of EXPECTED_DIM
            comes back. detail is a human-readable status string either way.
        """
        try:
            vec = self.embed("readiness probe")
        except EmbeddingError as e:
            return False, f"embed POST failed: {e}"

        if not vec:
            return False, "embed returned an empty vector"
        if len(vec) != self._expected_dim:
            return False, (
                f"dimension mismatch: got {len(vec)}, expected {self._expected_dim} "
                f"(wrong embedding model loaded, or embed_dim misconfigured?)"
            )
        return True, f"ready: {len(vec)}-dim vector, embed mode confirmed"

    def list_models(self) -> list[dict]:
        """
        GET /v1/models and return a normalized list of what the server serves
        (the Connection-tab model dropdown, the SillyTavern move).

        Parses the OpenAI-standard `data[]` array. For each entry returns
        {id, dim, n_ctx}: `id` is the model identifier (data[].id); `dim` is the
        embedding dimension if the server reports it (llama.cpp puts it at
        data[].meta.n_embd) else None; `n_ctx` is the train context if present.

        Robust: a server that omits `meta`, or returns a differently-shaped list,
        degrades to {id, dim=None, n_ctx=None} rather than raising. A server with
        no /v1/models (404) or unreachable raises EmbeddingError so the caller can
        fall back to manual entry.

        NOTE: we do NOT filter by `capabilities` — llama.cpp mislabels embedding
        models as capabilities:["completion"], so filtering would hide the only
        model on exactly the server we target. The readiness probe is the real gate.
        """
        try:
            resp = requests.get(f"{self._base_url}/v1/models", timeout=self._timeout)
            resp.raise_for_status()
        except requests.RequestException as e:
            raise EmbeddingError(
                f"could not list models at {self._base_url}/v1/models: {e}"
            ) from e

        try:
            data = resp.json().get("data", [])
        except ValueError as e:
            raise EmbeddingError(f"/v1/models returned non-JSON: {e}") from e
        if not isinstance(data, list):
            raise EmbeddingError("/v1/models 'data' is not a list")

        out: list[dict] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
            mid = item.get("id") or item.get("model") or item.get("name")
            if not mid:
                continue
            out.append(
                {
                    "id": str(mid),
                    "dim": meta.get("n_embd"),  # int or None
                    "n_ctx": meta.get("n_ctx_train"),  # int or None
                }
            )
        return out

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def dimension(self) -> Optional[int]:
        """Probe the embedding dimension. None if the server is unreachable."""
        try:
            return len(self.embed("dimension probe"))
        except EmbeddingError:
            return None
