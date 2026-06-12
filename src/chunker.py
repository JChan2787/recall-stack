"""
chunker.py — ingest-stage text chunker for recall-stack (Phase 5).

WHY THIS EXISTS
    Recall embeds a chunk into ONE averaged vector. A chunk that's too big
    truncates silently at the embed server's context cap (arctic: `-c 2048`, or
    8192 if relaunched) and dilutes — the critical sentence averaged away by the
    surrounding text. So prose must be cut to a sane token size BEFORE it's
    embedded. That cutting is THIS module.

WHERE IT RUNS (load-bearing — keep it here)
    INGEST-TIME ONLY. Chunk once when storing → embed each chunk → store each as
    its own memory (MemoryStore.add is one-text-one-memory; the content-hash ID
    dedups identical chunks for free). Retrieval NEVER chunks: it embeds the
    user's query WHOLE and searches existing vectors. A too-big QUERY is SKIPPED,
    not chunked (the oversized-input skip guard, a different mechanism). By the time vectors are in
    Chroma, a hand-written atomic entry and a chunked-PDF slice are
    indistinguishable downstream — so this is a pre-processor, not a hot-path step.

DESIGN
    - TOKENS, not characters. chars/token swings wildly (~4 for prose, ~2 for
      code/CSV), so a char-count cap has an unpredictable token size and would
      truncate past the embed cap. We count with tiktoken.
    - MODEL-AGNOSTIC tokenizer. The Connection tab can point the service at ANY
      embed model; a per-model tokenizer would break on swap. tiktoken's
      `cl100k_base` is an APPROXIMATE counter (~10–30% off arctic's real BERT
      tokenizer) — fine for a SIZED GATE as long as we leave headroom (chunk to
      ~400–500 tok against a 2048 cap, never chunk-to-the-brim).
    - BOUNDARIES > SIZE. Split on the structure the author already wrote
      (paragraph breaks, then lines) FIRST; only sub-split a single unit by raw
      token window when that unit ALONE exceeds the cap. Never cut blind
      mid-thought — a mid-sentence cut is dilution baked into the corpus.
    - OVERLAP as seam-insurance, on FORCED splits only. When one oversized unit
      is hard-cut into windows, carry ~overlap tokens from the end of each window
      into the next so an idea straddling the cut survives in both. Natural-
      boundary joins need no overlap (they already cut where ideas complete), so
      we don't pay for it there.
    - IDEMPOTENT PASS-THROUGH on atomic entries. A hand-curated corpus of
      atomic, already-under-cap entries passes through unchanged — the chunker
      returns [text]. (Bulk sources like PDFs/Notion dumps get the real work —
      same chunker, just exercised harder.)

PUBLIC API
    count_tokens(text) -> int
    chunk_text(text, max_tokens=450, overlap=45) -> list[str]
"""

from __future__ import annotations

import re

import tiktoken

# Model-agnostic approximate counter (see design note above). One encoding for the
# whole service regardless of which embed model the Connection tab points at.
_ENCODING_NAME = "cl100k_base"
_encoder = tiktoken.get_encoding(_ENCODING_NAME)

# Defaults: comfortably under arctic's `-c 2048` with headroom for the
# tiktoken-vs-BERT approximation. ~10% overlap. Both are tunable per call (the
# Controls-tab knobs feed them at ingest).
DEFAULT_MAX_TOKENS = 450
DEFAULT_OVERLAP = 45

# Hard floor so a tiny/zero cap can't loop forever on the windowing path.
_MIN_MAX_TOKENS = 8


def count_tokens(text: str) -> int:
    """Approximate token count via the shared cl100k_base encoder."""
    return len(_encoder.encode(text))


def _split_on_blank_lines(text: str) -> list[str]:
    """Paragraph units: runs separated by a blank line (one or more). Keeps each
    paragraph's own internal newlines; drops the blank separators. Empty pieces
    are filtered."""
    parts = re.split(r"\n\s*\n", text)
    return [p for p in parts if p.strip()]


def _split_on_newlines(text: str) -> list[str]:
    """Line units within a paragraph that's still too big as a whole."""
    return [ln for ln in text.split("\n") if ln.strip()]


def _window_tokens(text: str, max_tokens: int, overlap: int) -> list[str]:
    """
    HARD token-window split — the last resort for a single unit (one paragraph,
    or even one line) that alone exceeds the cap and has no internal newline
    boundary to exploit. Cuts the token stream into ≤max_tokens windows, carrying
    `overlap` tokens of context from the end of each window into the start of the
    next. This is the ONLY path that cuts mid-thought, and the only path that
    pays for overlap.
    """
    toks = _encoder.encode(text)
    if len(toks) <= max_tokens:
        return [text]

    step = max(1, max_tokens - overlap)  # overlap < max_tokens guaranteed by caller
    windows: list[str] = []
    start = 0
    while start < len(toks):
        window = toks[start : start + max_tokens]
        windows.append(_encoder.decode(window).strip())
        if start + max_tokens >= len(toks):
            break
        start += step
    return [w for w in windows if w]


def _emit_unit(unit: str, max_tokens: int, overlap: int) -> list[str]:
    """
    Reduce ONE unit to a list of within-cap chunks. A unit under the cap passes
    through whole. An oversized unit is split on its internal newlines first
    (a finer natural boundary); any resulting line still over the cap falls to
    the hard token window. This keeps blind mid-thought cuts to the genuine
    last resort.
    """
    if count_tokens(unit) <= max_tokens:
        return [unit]

    out: list[str] = []
    lines = _split_on_newlines(unit)
    # If the unit has no usable internal newline structure (single long line /
    # paragraph), go straight to the token window.
    if len(lines) <= 1:
        return _window_tokens(unit, max_tokens, overlap)

    # Re-accumulate the lines greedily, falling to the window only for a line
    # that is itself oversized.
    buf: list[str] = []
    buf_tok = 0
    for line in lines:
        lt = count_tokens(line)
        if lt > max_tokens:
            # flush what we have, then window the giant line on its own
            if buf:
                out.append("\n".join(buf))
                buf, buf_tok = [], 0
            out.extend(_window_tokens(line, max_tokens, overlap))
            continue
        if buf and buf_tok + lt > max_tokens:
            out.append("\n".join(buf))
            buf, buf_tok = [], 0
        buf.append(line)
        buf_tok += lt
    if buf:
        out.append("\n".join(buf))
    return out


def chunk_text(
    text: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """
    Split `text` into a list of chunks, each (approximately) ≤ max_tokens tokens,
    cutting on natural boundaries first and only window-splitting an oversized
    unit. Returns [text] unchanged when the whole thing already fits (the atomic-
    entry pass-through).

    Args:
        text: the prose to chunk. Code/exact payloads do NOT come here — those go
            to Codex behind a prose anchor (the core design routes around the
            hardest chunking case).
        max_tokens: per-chunk approximate token cap (cl100k_base). Leave headroom
            under the embed server's real context cap.
        overlap: tokens carried across a FORCED window cut for seam-insurance.
            Ignored on natural-boundary joins. Must be < max_tokens.

    Raises:
        ValueError: max_tokens below the hard floor, or overlap not in
            [0, max_tokens). Fail loud on bad configuration rather than
            silently loop or drop text.
    """
    if max_tokens < _MIN_MAX_TOKENS:
        raise ValueError(f"max_tokens must be >= {_MIN_MAX_TOKENS}, got {max_tokens}")
    if not (0 <= overlap < max_tokens):
        raise ValueError(f"overlap must be in [0, max_tokens={max_tokens}), got {overlap}")

    if not text.strip():
        return []

    # Atomic pass-through: the common case for a hand-curated corpus.
    if count_tokens(text) <= max_tokens:
        return [text]

    # Boundary-first: paragraphs, greedily packed; oversized paragraphs reduced
    # by _emit_unit (lines → window). Packing across paragraph boundaries means a
    # chunk can hold several small paragraphs, but a cut only ever lands ON a
    # paragraph boundary unless a single unit forces a window split.
    chunks: list[str] = []
    buf: list[str] = []
    buf_tok = 0
    for para in _split_on_blank_lines(text):
        pt = count_tokens(para)
        if pt > max_tokens:
            # Flush the accumulator, then emit the big paragraph's own sub-chunks.
            if buf:
                chunks.append("\n\n".join(buf))
                buf, buf_tok = [], 0
            chunks.extend(_emit_unit(para, max_tokens, overlap))
            continue
        if buf and buf_tok + pt > max_tokens:
            chunks.append("\n\n".join(buf))
            buf, buf_tok = [], 0
        buf.append(para)
        buf_tok += pt
    if buf:
        chunks.append("\n\n".join(buf))

    return [c for c in chunks if c.strip()]
