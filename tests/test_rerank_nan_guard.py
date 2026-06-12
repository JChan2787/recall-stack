"""
test_rerank_nan_guard.py — the reranker silent-poison (NaN) guard.

COLD tier: no embed server, no GPU, no real model. The whole point of the
monkeypatch is to force a NaN out of the "model" so we can prove the sanitizer in
Reranker.score() catches it — PyTorch propagates NaN silently (no exception), and a
NaN reaching the keep-or-drop comparison drops a memory with NO error (NaN >= t is
always False). This is the quietest, nastiest failure in the whole design, so it
gets a real test, not a read-the-code trust.

WHY a monkeypatch: Reranker.score() reads logits off self._model(**inputs). We can't
(and won't) run a real GPU forward in a unit test, and we couldn't reliably FORCE a
NaN out of the real model anyway (its math is well-conditioned). So we swap self._model
for a tiny fake whose forward returns a logits tensor with NaN at the yes/no token
positions, swap self._tokenizer for a fake that returns trivial token ids, then run
the REAL score() against it and assert it sanitizes NaN -> 0.0 (and logs loud).

The reranker lives in rerank-service/ (recall's private subcomponent — separate
process), NOT under src/, so we add it to the path here (conftest only puts src/ +
scripts/ on it).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# rerank-service/ is a sibling of src/ — not on the path the hub conftest sets up.
_RERANK_SVC = Path(__file__).resolve().parent.parent / "rerank-service"
sys.path.insert(0, str(_RERANK_SVC))

torch = pytest.importorskip("torch")  # COLD, but score() imports torch for the math

from reranker import Reranker  # noqa: E402


# ── Fakes ────────────────────────────────────────────────────────────────────


class _FakeTokenizer:
    """Minimal stand-in: score() calls it to tokenize the pairs, then .pad() to a
    batch tensor. We return one trivial token id per pair and let .pad() build the
    [batch, 1] tensors. padding_side is irrelevant here (single-token rows)."""

    def __call__(self, pairs, **kwargs):
        # One token per pair — score() will bolt prefix/suffix token-id lists on, but
        # we stubbed those empty (see the fixture), so input_ids stays [[0]] per pair.
        return {"input_ids": [[0] for _ in pairs]}

    def pad(self, inputs, **kwargs):
        ids = inputs["input_ids"]
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}


class _FakeOutput:
    def __init__(self, logits):
        self.logits = logits


class _NaNModel:
    """A fake model whose forward returns logits that are NaN at the yes/no token
    positions — exactly the silent-garbage PyTorch would propagate without throwing.
    The vocab is sized so true_id/false_id index in-range."""

    device = "cpu"

    def __init__(self, vocab_size: int, true_id: int, false_id: int):
        self._vocab = vocab_size
        self._true = true_id
        self._false = false_id

    def __call__(self, **inputs):
        batch = inputs["input_ids"].shape[0]
        # [batch, seq=1, vocab] — score() reads logits[:, -1, :].
        logits = torch.zeros((batch, 1, self._vocab), dtype=torch.float32)
        logits[:, -1, self._true] = float("nan")
        logits[:, -1, self._false] = float("nan")
        return _FakeOutput(logits)


def _make_loaded_reranker(model) -> Reranker:
    """Construct a Reranker and hand-wire it into the 'loaded' state with our fakes —
    bypassing load() entirely (no model files, no GPU). Mirrors exactly what a real
    successful load() sets: tokenizer, true/false ids, empty prefix/suffix, loaded=True."""
    r = Reranker(model_path="<fake>", device="cpu", torch_dtype="float32")
    r._model = model
    r._tokenizer = _FakeTokenizer()
    r._true_id = model._true
    r._false_id = model._false
    r._prefix_tokens = []  # empty so _FakeTokenizer's [[0]] rows stay [[0]]
    r._suffix_tokens = []
    r.loaded = True
    r.load_error = None
    return r


# ── The test ──────────────────────────────────────────────────────────────────


def test_nan_score_sanitized_to_zero(caplog):
    """A NaN out of the model is sanitized to 0.0 (never reaches the keep-line as a
    silent-False drop) AND logged loud (the failure is visible, not invisible)."""
    model = _NaNModel(vocab_size=10000, true_id=9693, false_id=2152)
    r = _make_loaded_reranker(model)

    import logging

    with caplog.at_level(logging.WARNING, logger="recall-rerank"):
        scores = r.score("any query", ["doc a", "doc b"])

    # Sanitized: every score is a clean 0.0, not NaN.
    assert scores == [0.0, 0.0], f"NaN not sanitized — got {scores!r}"
    for s in scores:
        assert s == s, "a NaN leaked through (s != s is the NaN self-inequality test)"

    # Loud: the guard logged a warning per poisoned score (visible, not silent).
    warnings = [rec for rec in caplog.records if rec.levelno >= logging.WARNING]
    assert warnings, "NaN was sanitized but NOT logged — the failure would be invisible"
    assert any("non-finite" in rec.getMessage() for rec in warnings)


def test_nan_would_have_silently_dropped_without_the_guard():
    """The WHY, made executable: prove that WITHOUT sanitizing, a NaN score fails the
    keep-line comparison silently (NaN >= threshold is False), which is exactly the
    invisible mis-drop the guard exists to prevent. This documents the threat the
    guard defends against — if this assertion ever flips, the threat model changed."""
    nan = float("nan")
    threshold = 0.05
    # The keep check in recall._apply_rerank is `s >= threshold`.
    assert (nan >= threshold) is False  # dropped...
    assert (nan < threshold) is False   # ...but NOT because it's "too low" — it's NaN.
    # i.e. a NaN is dropped with no way to tell it apart from a legit low score → the
    # guard converts it to a real 0.0 (which IS legitimately below the line) + a log.
