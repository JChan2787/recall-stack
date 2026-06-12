"""
RerankClient — HTTP client for the /v1/rerank endpoint.

Modeled on embedding_client.py's EmbeddingClient, NOT a reuse of it — the rerank
body shape is different (`{query, documents}` → `{results:[{index, relevance_score}]}`)
and the failure surface is different too (the rerank server ALWAYS returns HTTP 200
and rides failures in an `error` field, so HTTP status is NOT the signal — see below).

THE SERVER CONTRACT (read from rerank-service/server.py, not assumed):
    POST /v1/rerank  {model?, query, documents[], top_n?, instruct?}
      → 200 {results: [{index, relevance_score}], usage, error?}
      The server NEVER 500s (llama.cpp's bar): a not-loaded model or a scoring
      failure (OOM/NaN) comes back as 200 with results=[] and error="<reason>".
      So this client must inspect `error` AND validate the result set — an empty
      results list with no error means "no documents", but with an error means
      "the model failed, degrade".
    GET /health → {service, model_loaded: bool, detail, ...}
      reachable == model_loaded (the readiness signal, not mere liveness — same
      readiness-vs-liveness distinction as the embed side).

THE DEGRADE CONTRACT (the B-series failure modes): every failure here raises
RerankError, which recall catches and ships the vector-filtered survivors
UNRERANKED. This is STRICTLY SAFER than the embed degrade (embed-down → empty
injection): rerank-down → the coarse-gated set still ships, just without the fine
cut, because the reranker is purely additive.
    B1 connection refused (server not launched)  → RerankError
    B2 timeout (model hung / cold)               → RerankError
    B3 wrong server at the URL (embedder's 5559)  → /v1/rerank 404s, or the body
       is wrong-shaped → shape validation raises  → RerankError
    B4 partial/misaligned results (fewer scores than docs, or indices don't line
       up) → match BY index; any doc unscored → RerankError (never silently drop)
    B5 enabled && !reachable → reachable() reports it; recall/health degrade.
"""

import logging
from typing import Optional

import requests

logger = logging.getLogger(__name__)


class RerankError(Exception):
    """Raised when a rerank operation fails. Recall catches this and degrades to
    shipping the vector-filtered survivors UNRERANKED (the turn always survives)."""

    pass


class RerankClient:
    """HTTP client for scoring (query, documents) via the /v1/rerank endpoint."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 10.0,
        model: str = "default",
        instruct: str = "",
    ):
        """
        Args:
            base_url: Base URL of the rerank server (e.g. "http://127.0.0.1:5562").
                      Trailing slash is stripped.
            timeout: HTTP request timeout in seconds. The B2 (cold/hung) bound — the
                     server warms up at boot so a normal call is fast; a tight value
                     would only bite a genuinely-hung forward, which SHOULD degrade.
            model: Model name sent in requests. The server ignores it (serves whatever
                   was launched); kept for /v1/rerank format-compat + real servers.
            instruct: The deployment-specific rerank instruction string (recall
                      owns it). Sent on every call; "" → the server uses its
                      sane default.
        """
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._model = model
        self._instruct = instruct
        self._endpoint = f"{self._base_url}/v1/rerank"

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        """
        Score each document against the query. Returns a P(yes) ∈ [0,1] per document,
        IN INPUT ORDER (re-aligned by the response's `index`, never assumed positional).

        Raises:
            RerankError: on connection failure (B1), timeout (B2), wrong-server /
                bad-shape (B3), misaligned results (B4), or a server-side error
                (model not loaded / OOM / NaN). The caller degrades to unreranked.
        """
        if not documents:
            return []

        payload = {
            "model": self._model,
            "query": query,
            "documents": documents,
            "instruct": self._instruct,
        }

        try:
            resp = requests.post(self._endpoint, json=payload, timeout=self._timeout)
            resp.raise_for_status()
        except requests.ConnectionError as e:
            # B1 — server not launched.
            raise RerankError(
                f"Cannot connect to rerank server at {self._base_url}. "
                f"Is it running on {self._base_url.rsplit(':', 1)[-1]}? Error: {e}"
            ) from e
        except requests.Timeout as e:
            # B2 — model hung / cold (warmup should prevent the cold case).
            raise RerankError(
                f"Rerank request timed out after {self._timeout}s."
            ) from e
        except requests.HTTPError as e:
            # B3 — wrong server: an /v1/embeddings server 404s /v1/rerank.
            raise RerankError(
                f"Rerank server returned HTTP {resp.status_code}: {resp.text} "
                f"(is {self._base_url} actually a /v1/rerank server, not the embedder?)"
            ) from e

        try:
            data = resp.json()
        except ValueError as e:
            raise RerankError(f"rerank response was not JSON: {e}") from e

        # The server rides its failures in `error` with results=[] (it never 500s).
        # An explicit error = model not loaded / OOM / scoring failure → degrade.
        server_error = data.get("error")
        if server_error:
            raise RerankError(f"rerank server reported an error: {server_error}")

        # B3 (shape) — a server that answered 200 but isn't a rerank server (or a
        # malformed body) won't carry a `results` list of {index, relevance_score}.
        results = data.get("results")
        if not isinstance(results, list):
            raise RerankError(
                f"rerank response has no 'results' list (got {type(results).__name__}); "
                f"is {self._base_url} a /v1/rerank server?"
            )

        # B4 — match scores to docs BY index, never positionally. Build an
        # index→score map; require EVERY document index to be present. A missing or
        # out-of-range index (partial/misaligned results) → refuse, degrade, never
        # silently drop the unscored doc.
        by_index: dict[int, float] = {}
        for item in results:
            if not isinstance(item, dict):
                raise RerankError(f"rerank result item is not an object: {item!r}")
            idx = item.get("index")
            score = item.get("relevance_score")
            if not isinstance(idx, int) or not isinstance(score, (int, float)):
                raise RerankError(
                    f"rerank result item malformed (index={idx!r}, "
                    f"relevance_score={score!r})"
                )
            by_index[idx] = float(score)

        if len(by_index) != len(documents):
            raise RerankError(
                f"rerank returned {len(by_index)} scores for {len(documents)} "
                f"documents (misaligned) — degrading rather than mis-mapping"
            )
        try:
            return [by_index[i] for i in range(len(documents))]
        except KeyError as e:
            # An index in [0, len) is missing (e.g. got 0,1,3 for 3 docs).
            raise RerankError(
                f"rerank result indices don't cover all documents (missing {e})"
            ) from e

    def reachable(self) -> tuple[bool, str]:
        """
        READINESS — GET /health and report whether the MODEL is loaded (not mere
        port-liveness). reachable == model_loaded. This is the `rerank.reachable`
        signal the hub's /health surfaces and the B5 (enabled-but-down) warning
        keys off. Returns (ok, detail); never raises (a probe must be safe to call).
        """
        try:
            resp = requests.get(f"{self._base_url}/health", timeout=self._timeout)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as e:
            return False, f"rerank server unreachable at {self._base_url}: {e}"
        except ValueError as e:
            return False, f"rerank /health returned non-JSON: {e}"
        loaded = bool(data.get("model_loaded"))
        detail = data.get("detail") or ("ready" if loaded else "model not loaded")
        return loaded, detail

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def model(self) -> str:
        return self._model

    @property
    def instruct(self) -> str:
        return self._instruct
