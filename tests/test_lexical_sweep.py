"""
test_lexical_sweep.py — Phase 3 lexical sweep + 3-block format.

EMBED tier: the sweep is a secondary default-OFF path; the recall() integration needs
the embed server for the semantic pull half of the collision case.
"""

from __future__ import annotations

import pytest

from src.codex_store import CodexEntry
from src.recall import recall

pytestmark = pytest.mark.embed

SCOPE = "verify3"

KW_ID = "codex_relay_rearm"
KW_PAYLOAD = (
    "Re-arm the webhook relay: flush the deadletter queue, redeploy the relay "
    "build, then re-enable retries once the backlog drains."
)
KW_KEYWORDS = ["deadletter", "webhook relay"]

ANCHOR = (
    "In the atlas billing add-on there is a table of opaque account codes mapped "
    "to actual customer names; we mapped them by hand."
)
COLLIDE_ID = "codex_atlas_codemap"
COLLIDE_PAYLOAD = (
    "Atlas account code -> name map: read "
    "`atlas-ops/billing/code_map.md` for the full "
    "code->name dictionary."
)
COLLIDE_KEYWORDS = ["code_map"]


@pytest.fixture
def swept(live_store, codex_store):
    """A keyword-only entry + the billing pair (anchor + a collide entry)."""
    codex_store.add(CodexEntry(id=KW_ID, content=KW_PAYLOAD, index="atlas-ops", keywords=KW_KEYWORDS))
    codex_store.add(CodexEntry(id=COLLIDE_ID, content=COLLIDE_PAYLOAD, index="atlas-ops", keywords=COLLIDE_KEYWORDS))
    live_store.add(SCOPE, ANCHOR, occurred="2026-04-12", codex_refs=[COLLIDE_ID])
    return live_store, codex_store


def test_sweep_off_fires_nothing(swept):
    """1. with the sweep OFF, a keyword in the message fires no activated block."""
    store, codex = swept
    out = recall(store, [SCOPE], "remind me how to flush the deadletter queue on the relay",
                 top_k=5, relevance_threshold=0.3, codex_store=codex, lexical_sweep=False)
    assert "<activated-references>" not in out
    assert KW_PAYLOAD not in out


def test_sweep_on_keyword_only_entry(swept):
    """2. sweep ON: a keyword-only entry fires into activated, led by the keyword (not ID)."""
    store, codex = swept
    out = recall(store, [SCOPE], "remind me how to flush the deadletter queue on the relay",
                 top_k=5, relevance_threshold=0.3, codex_store=codex, lexical_sweep=True)
    assert "<activated-references>" in out
    assert KW_PAYLOAD in out
    assert '(matched keyword: "deadletter")' in out
    assert f"(id: {KW_ID})" not in out  # ID is not the activated handle


def test_sweep_respects_gates(swept):
    """3. sweep ON: a disabled entry does NOT fire on a keyword."""
    store, codex = swept
    codex.set_entry_enabled(KW_ID, False)
    out = recall(store, [SCOPE], "remind me how to flush the deadletter queue on the relay",
                 top_k=5, relevance_threshold=0.3, codex_store=codex, lexical_sweep=True)
    assert KW_PAYLOAD not in out


def test_collision_content_once_stub_in_activated(swept):
    """4. an entry reached by BOTH pointer-follow and sweep: content once in linked,
    see-also stub in activated."""
    store, codex = swept
    out = recall(store, [SCOPE], "that account code mapping for atlas billing — pull up code_map",
                 top_k=5, relevance_threshold=0.3, codex_store=codex, lexical_sweep=True)
    assert out.count(COLLIDE_PAYLOAD) == 1
    linked_half = out.split("<activated-references>")[0]
    assert f"(id: {COLLIDE_ID})" in linked_half
    assert f"see {COLLIDE_ID} under Linked references" in out


def test_engine_wired_second_keyword(swept):
    """5. the second keyword ('webhook relay') also matches and fires (matcher is wired)."""
    store, codex = swept
    out = recall(store, [SCOPE], "what's the webhook relay setup for again",
                 top_k=5, relevance_threshold=0.3, codex_store=codex, lexical_sweep=True)
    assert KW_PAYLOAD in out
    assert '(matched keyword: "webhook relay")' in out
