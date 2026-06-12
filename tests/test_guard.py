"""
test_guard.py — oversized-input recall guard.

UNIT tier (no embed server): proves the SKIP path by monkeypatching api.run_recall
with a spy — "skipped retrieval" == "run_recall never called", so the test is
independent of 5559. The env-isolation (throwaway corpus/config) is handled at
conftest import time (see conftest module docstring); the gate value is pinned to 300
there. This is the proof-of-pattern file: it exercises the exact import-order / env
isolation the whole api+embed tier relies on, with NO embed dependency.

The marker words match the ACTUAL api.py marker ("recall skipped" + "limit") — NOT
the phantom "too large" string an earlier draft of this assertion invented.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import src.api as api
from src.chunker import count_tokens
from src.config import load_config

LIMIT = 300  # pinned in conftest via RECALL_STACK_MAX_INPUT_TOKENS


@pytest.fixture
def client():
    return TestClient(api.app)


class RunRecallSpy:
    """Stand-in for api.run_recall: records calls so the SKIP path can be proven to
    never reach it (no embed, no sweep). Returns a sentinel so the normal path is
    distinguishable from the skip marker."""

    def __init__(self):
        self.calls = 0
        self.last_message = None

    def __call__(self, *args, **kwargs):
        self.calls += 1
        self.last_message = kwargs.get("message")
        return "SENTINEL_NORMAL_RECALL_BLOCK"


def test_health_reports_max_input_tokens(client):
    """1. /health surfaces the gate field at its pinned boot value."""
    h = client.get("/health").json()
    assert h.get("max_input_tokens") == LIMIT


def test_max_input_tokens_set_and_clamp(client):
    """2. runtime set reflected in /health; clamps to [256, 32000]."""
    set_ = client.post("/max-input-tokens", json={"max_input_tokens": 1200}).json()
    health_val = client.get("/health").json().get("max_input_tokens")
    hi = client.post("/max-input-tokens", json={"max_input_tokens": 999999}).json()
    lo = client.post("/max-input-tokens", json={"max_input_tokens": 1}).json()
    try:
        assert set_["ok"] and set_["max_input_tokens"] == 1200 and health_val == 1200
        assert hi["max_input_tokens"] == 32000  # clamps high
        assert lo["max_input_tokens"] == 256  # clamps to floor
    finally:
        client.post("/max-input-tokens", json={"max_input_tokens": LIMIT})  # restore


def test_oversized_skips_retrieval(client, monkeypatch):
    """3. oversized prompt → run_recall NEVER called (no embed/sweep) + honest marker."""
    spy = RunRecallSpy()
    monkeypatch.setattr(api, "run_recall", spy)

    big = "data point " * 400  # ~800 tokens, well over 300
    assert count_tokens(big) > LIMIT, "test prompt not actually oversized"
    resp = client.post("/recall", json={"prompt": big}).json()
    ctx = resp["additionalContext"]
    low = ctx.lower()

    assert spy.calls == 0, "retrieval ran on an oversized prompt (embed/sweep not skipped)"
    assert "recall skipped" in low and "limit" in low, f"missing honest skip marker: {ctx[:120]!r}"
    assert "SENTINEL_NORMAL_RECALL_BLOCK" not in ctx


def test_under_threshold_runs_normal(client, monkeypatch):
    """4. under-threshold prompt → run_recall called once (normal path), no marker."""
    spy = RunRecallSpy()
    monkeypatch.setattr(api, "run_recall", spy)

    small = "did this match the bridge pattern"
    assert count_tokens(small) <= LIMIT, "control prompt not actually small"
    resp = client.post("/recall", json={"prompt": small}).json()

    assert spy.calls == 1
    assert resp["additionalContext"] == "SENTINEL_NORMAL_RECALL_BLOCK"


def test_boundary_at_limit_vs_over(client, monkeypatch):
    """5. exactly-at-limit ships normal; strictly over skips. The equality edge is
    tokenizer-dependent (best-effort); the strict-over half is the contract."""
    spy = RunRecallSpy()
    monkeypatch.setattr(api, "run_recall", spy)

    unit = "word"
    s = ""
    while count_tokens(s) < LIMIT:
        s = (s + " " + unit).strip()
    at_limit = s if count_tokens(s) == LIMIT else None

    if at_limit is not None:
        spy.calls = 0
        client.post("/recall", json={"prompt": at_limit})
        assert spy.calls == 1, "exactly-at-limit must take the normal path (not over)"
    # else: couldn't land exactly on LIMIT with this tokenization — strict-over still holds.

    over = (at_limit or s) + " " + unit + " " + unit  # > LIMIT for sure
    spy.calls = 0
    over_resp = client.post("/recall", json={"prompt": over}).json()
    assert spy.calls == 0
    assert "recall skipped" in over_resp["additionalContext"].lower()


def test_oversized_does_not_consume_force(client):
    """6. a pending /force survives an oversized turn (not consumed) for the next turn."""
    client.post("/force", json={"kind": "codex", "codex_ids": ["codex_survives"]})
    before = client.get("/health").json()["force_pending"]["codex"]
    client.post("/recall", json={"prompt": "data point " * 400})  # oversized
    after = client.get("/health").json()["force_pending"]["codex"]
    assert before == 1 and after == 1, f"force consumed on oversized turn: {before} -> {after}"


def test_top_k_persists_to_config(client):
    """7. a Controls setter writes back to config.toml (settings must PERSIST, not
    live session-only): on disk, reloads, and a re-set replaces the line in place
    (not duplicated). top_k chosen because it has no env override shadowing the file
    (max_input_tokens IS env-pinned here)."""
    cfg_path = Path(os.environ["RECALL_STACK_CONFIG_PATH"])

    client.post("/top-k", json={"top_k": 7})
    on_disk = cfg_path.exists() and "top_k = 7" in cfg_path.read_text(encoding="utf-8")
    reloaded = load_config(config_path=str(cfg_path)).top_k

    client.post("/top-k", json={"top_k": 9})  # re-set: same line replaced, not appended
    txt = cfg_path.read_text(encoding="utf-8")
    replaced_in_place = txt.count("top_k =") == 1 and "top_k = 9" in txt

    assert on_disk, "top_k not written to config.toml"
    assert reloaded == 7, f"fresh load_config did not read back 7, got {reloaded}"
    assert replaced_in_place, "re-set duplicated the key instead of replacing in place"
