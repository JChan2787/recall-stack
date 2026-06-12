"""
test_codex_bridge.py — Phase 2 memory-anchored Codex.

EMBED tier: a fuzzy prose query bridges to its anchor and injects the linked Codex
payload, gates suppress it, dedup holds, an unrelated query injects nothing.
"""

from __future__ import annotations

import pytest

from src.codex_store import CodexEntry
from src.recall import recall

pytestmark = pytest.mark.embed  # every test here needs the live embed server

SCOPE = "verify"

ANCHOR = (
    "In the atlas billing add-on there is a table of opaque account codes mapped "
    "to actual customer names. The vendor used opaque codes for export "
    "compliance; we mapped them by hand during the migration."
)
ANCHOR2 = (
    "That account mapping thing for atlas billing — the code-to-name "
    "lookup we built manually."
)
CODEX_ID = "codex_atlas_codemap"
CODEX_PAYLOAD = (
    "Atlas account code -> name map: read "
    "`atlas-ops/billing/code_map.md` for the full "
    "code->name dictionary (ACME-7, NORTH-2, HARBOR-9, ...)."
)
CONTROL = "What is a good sourdough starter recipe and how long should it ferment?"
FUZZY = "that code thing for atlas billing, the account name mapping"


@pytest.fixture
def bridged(live_store, codex_store):
    """The billing pair + a second anchor pointing at the same entry (dedup setup)."""
    live_store.add(SCOPE, ANCHOR, occurred="2026-04-12", codex_refs=[CODEX_ID])
    live_store.add(SCOPE, ANCHOR2, occurred="2026-04-12", codex_refs=[CODEX_ID])
    codex_store.add(CodexEntry(id=CODEX_ID, content=CODEX_PAYLOAD, index="atlas-billing"))
    return live_store, codex_store


def test_bridge_injects_linked_payload(bridged):
    """1. fuzzy prose pulls the anchor AND injects the linked Codex payload."""
    store, codex = bridged
    out = recall(store, [SCOPE], FUZZY, top_k=5, relevance_threshold=0.3, codex_store=codex)
    assert "account codes" in out, "anchor prose not recalled"
    assert "<linked-references>" in out and "code_map.md" in out, "linked payload not injected"


def test_dedup_two_anchors_one_payload(bridged):
    """4. two anchors → the same entry fires exactly once."""
    store, codex = bridged
    out = recall(store, [SCOPE], FUZZY, top_k=5, relevance_threshold=0.3, codex_store=codex)
    assert out.count(CODEX_PAYLOAD) == 1


def test_gate_2a_disabled_entry_suppresses_payload(bridged):
    """2. disabling the entry suppresses the payload; prose still ships."""
    store, codex = bridged
    codex.set_entry_enabled(CODEX_ID, False)
    out = recall(store, [SCOPE], FUZZY, top_k=5, relevance_threshold=0.3, codex_store=codex)
    assert "account codes" in out
    assert "<linked-references>" not in out


def test_gate_2b_disabled_index_suppresses_payload(bridged):
    """3. disabling the index suppresses the payload; prose still ships."""
    store, codex = bridged
    codex.set_index_enabled("atlas-billing", False)
    out = recall(store, [SCOPE], FUZZY, top_k=5, relevance_threshold=0.3, codex_store=codex)
    assert "account codes" in out
    assert "<linked-references>" not in out


def test_no_anchor_control_injects_nothing(bridged):
    """5. an unrelated query injects neither anchor nor payload."""
    store, codex = bridged
    out = recall(store, [SCOPE], CONTROL, top_k=5, relevance_threshold=0.3, codex_store=codex)
    assert out == ""
