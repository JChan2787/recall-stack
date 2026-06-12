"""
reranker.py — the Qwen3-Reranker-0.6B model wrapper.

THE STEADY-ABSOLUTE SCORING PATH (empirically proven). This serves the SAME model
an earlier llama.cpp path served, but via raw `transformers` `AutoModelForCausalLM` —
the model card's per-pair LogitScore path. The difference is load-bearing:

    llama.cpp `--pooling rank`  → within-batch softmax → scores MOVE with their
                                  neighbors (2e-10 alone vs 0.99 batched for the
                                  SAME pair). Unusable for keep-or-drop. REJECTED.
    transformers (this file)    → independent per-pair P(yes) from a 2-token
                                  (yes/no) log-softmax on the final-token logits.
                                  Batch-INDEPENDENT (Paris pair 0.9975586 to 7
                                  digits across 4 batch contexts). This is the
                                  steady absolute signal the keep-or-drop slider
                                  thresholds against.

The score is `P(yes)`: read the final-token logits, take [false_logit, true_logit],
log_softmax over those two, exp() the `yes` index. Bounded 0–1. The scoring code
below is LIFTED VERBATIM from the model card (Qwen3-Reranker-0.6B README → the
transformers usage block) — do NOT "improve" it; its exactness is why the scores
are steady. The yes/no token IDs are read from the model's tokenizer at load
(`convert_tokens_to_ids`), cross-checked against `1_LogitScore/config.json`
(true=9693, false=2152) so a tokenizer surprise fails LOUD instead of scoring
garbage silently.

CRITICAL: `padding_side='left'`. The score reads `logits[:, -1, :]` — the TRUE
last token. With right-padding, the last position is a pad token and every score
is garbage. Left-padding keeps the real final token in the last slot. (The model
card sets this; we assert it.)

FAILURE POSTURE (llama.cpp's bar: stay up, never 500):
  - load failure → raised to the caller (server stays up, reports model_loaded=False)
  - CUDA OOM mid-score → caught, empty_cache(), raised as RerankOOM (server returns
    a clean error body; recall degrades to unreranked). OOM policy = (a) clean-fail,
    a locked decision — no batch-1 retry (premature for a 0.6B scoring ~5 short docs).
  - NaN/inf score → sanitized to 0.0 + logged (the silent-poison guard: a NaN
    reaching the keep-or-drop threshold compares False and drops wrongly with NO
    error — the quietest failure in the whole design).
"""

from __future__ import annotations

import gc
import logging
import math
from typing import Optional

logger = logging.getLogger("recall-rerank")

# The model card's exact prompt scaffold. The body between prefix and suffix is
# `<Instruct>: ...\n<Query>: ...\n<Document>: ...` (format_instruction). The suffix
# ends in the assistant turn with an EMPTY <think> block — the model emits its
# yes/no judgment at the next token, which is the one we score.
_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based "
    'on the Query and the Instruct provided. Note that the answer can only be "yes" '
    'or "no".<|im_end|>\n<|im_start|>user\n'
)
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

# The default instruction (the model card's, used when a caller passes no `instruct`).
# recall-stack owns its own task-specific instruction and passes it per call — this is
# only the fallback for a bare request (keeps the server a dumb general scorer).
_DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)

# Cross-check values from 1_LogitScore/config.json (fail loud if the tokenizer
# disagrees — a silent token-id drift would score the wrong logit).
_EXPECTED_TRUE_ID = 9693
_EXPECTED_FALSE_ID = 2152


class RerankError(Exception):
    """Base for rerank failures (mirrors EmbeddingError on the embed side)."""


class RerankLoadError(RerankError):
    """Model could not be loaded (bad path, corrupt weights, bad device, OOM-at-load)."""


class RerankOOM(RerankError):
    """CUDA ran out of memory mid-score. The call is failed clean (policy (a): clean-fail)."""


def _format_instruction(instruction: str, query: str, doc: str) -> str:
    """The model card's format_instruction, verbatim shape."""
    return (
        f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"
    )


class Reranker:
    """
    Wraps Qwen3-Reranker-0.6B for steady-absolute per-pair P(yes) scoring.

    Lazy of nothing — the model is loaded eagerly in `load()` (called once from the
    server's lifespan startup) so a bad model/device fails at BOOT, not on the first
    request. `scored()` is the hot path; it is `@torch.no_grad` and batches all
    (query, doc) pairs of one request into a single forward.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        max_length: int = 8192,
        torch_dtype: str = "bfloat16",
    ):
        """
        Args:
            model_path: local path to the Qwen3-Reranker-0.6B-hf repo.
            device: ANY torch device string passed straight to `.to(device)` —
                "cuda", "cuda:N" (any N), or "cpu". NOT pre-enumerated (the
                "dumb device-taker" rule): we hand the string to torch and
                let torch validate it, so `cuda:11` just works on a 12-GPU box and
                fails loud on a 2-GPU one. (CUDA_VISIBLE_DEVICES is the canonical
                card-SELECTOR knob; this picks cpu-vs-cuda within what's visible.)
            max_length: token cap per (query+doc) pair. Model card default 8192;
                our memories are short, so this is a generous ceiling.
            torch_dtype: "bfloat16" (the model's native dtype) / "float16" / "float32".
        """
        self.model_path = model_path
        self.device = device
        self.max_length = max_length
        self.torch_dtype = torch_dtype
        self._model = None
        self._tokenizer = None
        self._true_id: Optional[int] = None
        self._false_id: Optional[int] = None
        self._prefix_tokens: list[int] = []
        self._suffix_tokens: list[int] = []
        self.loaded = False
        self.load_error: Optional[str] = None

    def load(self) -> None:
        """
        Load model + tokenizer onto the device. Raises RerankLoadError on ANY
        failure (bad path, corrupt weights, invalid/OOM device) so the server can
        stay up with model_loaded=False and report `self.load_error` on /health.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        try:
            # padding_side='left' is MANDATORY — the score reads the true last
            # token at logits[:, -1, :]; right-padding would score a pad token.
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, padding_side="left"
            )
            dtype = getattr(torch, self.torch_dtype)
            # `dtype=` (transformers ≥4.56 renamed it from `torch_dtype=`, which now
            # warns deprecated). Same value; the kwarg name changed.
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path, dtype=dtype
            )
            # .to(device) is where a bad device string / OOM-at-load surfaces. We
            # do NOT enumerate devices — torch validates the string.
            model = model.to(self.device).eval()
            self._model = model
        except torch.cuda.OutOfMemoryError as e:
            self.load_error = (
                f"CUDA OOM loading on {self.device!r} — free VRAM or pick another "
                f"--device. ({e})"
            )
            raise RerankLoadError(self.load_error) from e
        except Exception as e:  # bad path, corrupt safetensors, invalid device str
            self.load_error = f"model load failed ({self.model_path!r} on {self.device!r}): {e}"
            raise RerankLoadError(self.load_error) from e

        # Resolve yes/no token ids and cross-check against 1_LogitScore/config.json.
        self._true_id = self._tokenizer.convert_tokens_to_ids("yes")
        self._false_id = self._tokenizer.convert_tokens_to_ids("no")
        if self._true_id != _EXPECTED_TRUE_ID or self._false_id != _EXPECTED_FALSE_ID:
            self.load_error = (
                f"tokenizer yes/no ids ({self._true_id}/{self._false_id}) do not "
                f"match the model's LogitScore head ({_EXPECTED_TRUE_ID}/"
                f"{_EXPECTED_FALSE_ID}) — wrong tokenizer or wrong model. Refusing "
                "to score (would read the wrong logit silently)."
            )
            raise RerankLoadError(self.load_error)

        self._prefix_tokens = self._tokenizer.encode(_PREFIX, add_special_tokens=False)
        self._suffix_tokens = self._tokenizer.encode(_SUFFIX, add_special_tokens=False)
        self.loaded = True
        self.load_error = None
        logger.info(
            "reranker loaded: %s on %s (dtype=%s, yes=%d/no=%d)",
            self.model_path, self.device, self.torch_dtype,
            self._true_id, self._false_id,
        )

    def warmup(self) -> None:
        """
        One throwaway forward pass so the model reports `ready` only when genuinely
        HOT (the cold-first-call gap: the first transformers
        forward after load is slow, and a tight recall rerank_timeout would time out
        EVERY session's first message and degrade, looking broken when it's just
        cold). Best-effort: a warmup failure is logged, not fatal (the real score
        path has its own guards).
        """
        if not self.loaded:
            return
        try:
            self.score("warmup query", ["warmup document"], instruction=None)
            logger.info("reranker warmup forward-pass complete (model is hot)")
        except Exception as e:  # noqa: BLE001 — warmup must never crash boot
            logger.warning("reranker warmup failed (non-fatal): %s", e)

    def score(
        self, query: str, documents: list[str], instruction: Optional[str] = None
    ) -> list[float]:
        """
        Score each document against the query. Returns a P(yes) ∈ [0,1] per doc,
        in input order. Batch-INDEPENDENT (the steady-absolute property).

        Raises:
            RerankLoadError: if called before a successful load().
            RerankOOM:       CUDA OOM mid-score (policy (a): clean-fail).
            RerankError:     any other scoring failure.
        """
        if not self.loaded or self._model is None:
            raise RerankLoadError(self.load_error or "reranker not loaded")
        if not documents:
            return []

        import torch

        instr = instruction if instruction else _DEFAULT_INSTRUCTION
        pairs = [_format_instruction(instr, query, doc) for doc in documents]

        try:
            # Tokenize the bodies (no special tokens — prefix/suffix carry the
            # chat scaffold), reserve room for prefix+suffix, then bolt them on.
            inputs = self._tokenizer(
                pairs,
                padding=False,
                truncation="longest_first",
                return_attention_mask=False,
                max_length=self.max_length
                - len(self._prefix_tokens)
                - len(self._suffix_tokens),
            )
            for i, ele in enumerate(inputs["input_ids"]):
                inputs["input_ids"][i] = (
                    self._prefix_tokens + ele + self._suffix_tokens
                )
            # No max_length on .pad(): truncation already enforced the cap in the
            # tokenize() call above. .pad() ignores max_length unless
            # padding='max_length' (it pads to the batch's longest) — passing it here
            # is a redundant no-op transformers nags about. Drop it; the cap stands.
            inputs = self._tokenizer.pad(
                inputs, padding=True, return_tensors="pt"
            )
            for key in inputs:
                inputs[key] = inputs[key].to(self._model.device)

            with torch.no_grad():
                # The verbatim model-card scoring: final-token logits → [false,true]
                # → log_softmax over the 2 → exp the `yes` index = P(yes).
                batch_logits = self._model(**inputs).logits[:, -1, :]
                true_vec = batch_logits[:, self._true_id]
                false_vec = batch_logits[:, self._false_id]
                stacked = torch.stack([false_vec, true_vec], dim=1)
                stacked = torch.nn.functional.log_softmax(stacked, dim=1)
                scores = stacked[:, 1].exp().tolist()
        except torch.cuda.OutOfMemoryError as e:
            # Policy (a): clean-fail. Free what we can so the NEXT (smaller)
            # call can still succeed instead of the OOM wedging the whole process.
            torch.cuda.empty_cache()
            logger.warning("rerank CUDA OOM on %d docs — call failed clean", len(documents))
            raise RerankOOM(
                f"CUDA OOM scoring {len(documents)} documents — call failed (recall "
                f"degrades to unreranked). {e}"
            ) from e
        except Exception as e:
            raise RerankError(f"scoring failed: {e}") from e

        # Silent-poison guard: a NaN/inf score compares False against any
        # keep-line and drops the doc with NO error. Sanitize to 0.0 + log so the
        # failure is visible, never invisible.
        clean: list[float] = []
        for i, s in enumerate(scores):
            if s is None or math.isnan(s) or math.isinf(s):
                logger.warning(
                    "rerank produced a non-finite score (%r) for doc %d — "
                    "sanitized to 0.0 (would have silently mis-dropped)", s, i
                )
                clean.append(0.0)
            else:
                # Clamp to [0,1] — log_softmax→exp is mathematically in-range, but a
                # float-edge 1.0000001 must never confuse a downstream == compare.
                clean.append(max(0.0, min(1.0, float(s))))
        return clean

    def unload(self) -> None:
        """
        Release the model + free VRAM (the shutdown spec). Called from
        the server's lifespan teardown on SIGINT/SIGTERM so the ~1.2GB is released
        promptly instead of lingering until the OS reaps the process — courteous to
        the embedder sharing the card, and a quick relaunch doesn't fight its own
        stale allocation. Best-effort; never raises (we're already shutting down).
        """
        try:
            import torch

            self._model = None
            self._tokenizer = None
            self.loaded = False
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("reranker unloaded, VRAM released")
        except Exception as e:  # noqa: BLE001 — teardown must never crash
            logger.warning("reranker unload hit an error (ignored on shutdown): %s", e)
