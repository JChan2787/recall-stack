"""
test_chunker.py — ingest-stage chunker (Phase 5).

UNIT tier (pure function, no I/O, no embed): chunk_text(text, max_tokens, overlap).
"""

from __future__ import annotations

import tiktoken

from src.chunker import chunk_text, count_tokens


def _enc_len(text: str) -> int:
    """Token count via the raw encoder, for the no-overlap window-count baseline."""
    return len(tiktoken.get_encoding("cl100k_base").encode(text))


def test_atomic_passthrough():
    """1. text under the cap returns [text] unchanged."""
    atomic = "A short, atomic memory. The deploy finished; the build was green."
    assert chunk_text(atomic, max_tokens=450, overlap=45) == [atomic]


def test_empty_and_whitespace():
    """2. empty / whitespace-only -> []."""
    assert chunk_text("", 450, 45) == []
    assert chunk_text("   \n\n  ", 450, 45) == []


def test_every_chunk_within_cap():
    """3. no emitted chunk exceeds the cap (the whole point: no chunk truncates)."""
    paras = [f"Paragraph number {i}. " + "word " * 30 for i in range(20)]
    doc = "\n\n".join(paras)
    cap = 60
    chunks = chunk_text(doc, max_tokens=cap, overlap=6)
    assert chunks, "expected multiple chunks for an oversized doc"
    assert all(count_tokens(c) <= cap for c in chunks), \
        f"a chunk exceeded cap {cap}: {[count_tokens(c) for c in chunks]}"


def test_boundary_first_no_mid_para_cut():
    """4. paragraphs that each fit are never cut mid-unit (all appear intact)."""
    paras = [f"Paragraph number {i}. " + "word " * 30 for i in range(20)]
    doc = "\n\n".join(paras)
    chunks = chunk_text(doc, max_tokens=60, overlap=6)
    joined = "\n\n".join(chunks)
    assert all(p in joined for p in paras)


def test_greedy_packing():
    """5. small paragraphs under the cap ride in one chunk."""
    tiny = "First tiny para.\n\nSecond tiny para."
    assert chunk_text(tiny, max_tokens=450, overlap=45) == [tiny]


def test_oversized_paragraph_windowed_with_overlap():
    """6. an oversized single paragraph splits into overlapping windows within cap."""
    big_line = "token " * 300  # ~300 tokens, one paragraph, no newline
    cap, ov = 50, 10
    r = chunk_text(big_line, max_tokens=cap, overlap=ov)
    assert len(r) >= 2, "oversized line should produce multiple windows"
    assert all(count_tokens(c) <= cap for c in r)
    # Overlap means MORE windows than a no-overlap split would need.
    no_overlap_windows = -(-_enc_len(big_line) // cap)  # ceil division
    assert len(r) > no_overlap_windows, "overlap did not add windows (no straddle carry)"


def test_natural_split_lossless():
    """7. every paragraph is recoverable from the chunk set (nothing dropped)."""
    paras = [f"Paragraph number {i}. " + "word " * 30 for i in range(20)]
    doc = "\n\n".join(paras)
    joined = "\n\n".join(chunk_text(doc, max_tokens=60, overlap=6))
    assert all(p in joined for p in paras)


def test_validation_raises():
    """8. sub-floor max_tokens and overlap>=max_tokens both raise ValueError."""
    import pytest

    with pytest.raises(ValueError):
        chunk_text("x", max_tokens=2, overlap=0)  # below floor
    with pytest.raises(ValueError):
        chunk_text("x", max_tokens=50, overlap=50)  # overlap not < cap


def test_count_tokens_sane():
    """9. count_tokens is non-zero and grows with length."""
    assert count_tokens("a") >= 1
    assert count_tokens("a b c d e") > count_tokens("a")
