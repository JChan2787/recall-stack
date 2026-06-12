"""
test_crud.py — Phase 4 backend CRUD / curation layer.

MIXED tier: memory + codex CRUD need the embed server (add/edit/move re-embed) →
@pytest.mark.embed. The SalienceTracker.set/clamp check is pure logic → unmarked (cold).

Each test gets a FRESH live store/codex (per-test isolation) and seeds only what it
needs, instead of one shared mutating store.
"""

from __future__ import annotations

import pytest

from src.codex_store import CodexEntry
from src.recall import recall
from src.salience import SalienceConfig, SalienceTracker

M1 = "The atlas service was migrated off the legacy cluster on 2026-03-03; the old cluster still exists."
M2 = "The bridge streams game state as newline-delimited JSON over TCP (adapted from SpindL)."
M3 = "The atlas exporter needs the legacy locale files deleted to run in headless mode."
CODEX_ID = "codex_bridge_transport"
CODEX_PAYLOAD = "Transport: plain TCP + newline JSON on 127.0.0.1:49170. No HTTP."


# ── MEMORY CRUD (embed) ─────────────────────────────────────────────────────


@pytest.mark.embed
def test_list_all_includes_disabled(live_store):
    """1. list_all returns ALL memories incl. a disabled one."""
    id1 = live_store.add("alpha", M1, occurred="2026-03-03")
    id2 = live_store.add("alpha", M2)
    live_store.add("alpha", M3)
    live_store.update_metadata("alpha", id2, enabled=False)
    listed = live_store.list_all("alpha")
    assert len(listed) == 3
    assert any(not m["metadata"].get("enabled", True) for m in listed)
    assert id1  # sanity


@pytest.mark.embed
def test_enable_toggle_in_place(live_store):
    """2. re-enabled memory ships from query again (toggle in place, id stable)."""
    id2 = live_store.add("alpha", M2)
    live_store.update_metadata("alpha", id2, enabled=False)
    live_store.update_metadata("alpha", id2, enabled=True)
    q = live_store.query("alpha", "game state JSON over TCP", top_k=5)
    assert any(r["id"] == id2 for r in q)


@pytest.mark.embed
def test_occurred_set_and_clear(live_store):
    """3. occurred edits then clears ('' → [date unknown])."""
    id3 = live_store.add("alpha", M3)
    live_store.update_metadata("alpha", id3, occurred="2026-04-19")
    after_set = next(m for m in live_store.list_all("alpha") if m["id"] == id3)
    live_store.update_metadata("alpha", id3, occurred="")
    after_clear = next(m for m in live_store.list_all("alpha") if m["id"] == id3)
    assert after_set["metadata"].get("occurred") == "2026-04-19"
    assert "occurred" not in after_clear["metadata"]


@pytest.mark.embed
def test_codex_refs_set_and_clear(live_store):
    """4. codex_refs anchor link sets (list round-trip) then clears."""
    id2 = live_store.add("alpha", M2)
    live_store.update_metadata("alpha", id2, codex_refs=[CODEX_ID])
    linked = next(m for m in live_store.list_all("alpha") if m["id"] == id2)
    live_store.update_metadata("alpha", id2, codex_refs=[])
    unlinked = next(m for m in live_store.list_all("alpha") if m["id"] == id2)
    assert linked["metadata"].get("codex_refs") == [CODEX_ID]
    assert not unlinked["metadata"].get("codex_refs")


@pytest.mark.embed
def test_edit_content_rekeys(live_store):
    """5. edit_content re-keys (new id, old gone, occurred carried)."""
    id1 = live_store.add("alpha", M1, occurred="2026-03-03")
    new_id = live_store.edit_content("alpha", id1, M1 + " No expectation of recall.")
    listed_ids = {m["id"] for m in live_store.list_all("alpha")}
    edited = next((m for m in live_store.list_all("alpha") if m["id"] == new_id), None)
    assert new_id and new_id != id1
    assert id1 not in listed_ids and new_id in listed_ids
    assert edited and edited["metadata"].get("occurred") == "2026-03-03"


@pytest.mark.embed
def test_move_across_scopes(live_store):
    """6. move relocates a memory (id preserved, src emptied)."""
    id3 = live_store.add("alpha", M3)
    moved = live_store.move("alpha", id3, "beta")
    assert moved == id3
    assert live_store.count("beta") == 1
    assert all(m["id"] != id3 for m in live_store.list_all("alpha"))


@pytest.mark.embed
def test_delete_and_missing_noop(live_store):
    """7. delete removes by id; deleting a missing id is a no-op (False)."""
    id3 = live_store.add("beta", M3)
    assert live_store.delete("beta", id3) is True
    assert live_store.delete("beta", "deadbeef" * 8) is False
    assert live_store.count("beta") == 0


# ── CODEX CRUD (embed for the dangling-ref recall; rest is JSON) ─────────────


@pytest.mark.embed
def test_codex_edit_in_place(codex_store):
    """8. codex content/keywords/index edit in place (id stable)."""
    codex_store.add(CodexEntry(id=CODEX_ID, content="OLD", index="atlas-ops"))
    codex_store.update_content(CODEX_ID, CODEX_PAYLOAD)
    codex_store.update_keywords(CODEX_ID, ["tcp", "transport"])
    codex_store.set_index(CODEX_ID, "network")
    e = codex_store.get(CODEX_ID)
    assert e and e.content == CODEX_PAYLOAD
    assert e.keywords == ["tcp", "transport"]
    assert e.index == "network"


@pytest.mark.embed
def test_codex_gate_toggles(codex_store):
    """9. entry gate (2a) + index gate (2b) both enforced via toggles."""
    codex_store.add(CodexEntry(id=CODEX_ID, content=CODEX_PAYLOAD, index="network"))
    codex_store.set_entry_enabled(CODEX_ID, False)
    gated_off = codex_store.get_enabled_entry(CODEX_ID)
    codex_store.set_entry_enabled(CODEX_ID, True)
    codex_store.set_index_enabled("network", False)
    idx_off = codex_store.get_enabled_entry(CODEX_ID)
    codex_store.set_index_enabled("network", True)
    gated_on = codex_store.get_enabled_entry(CODEX_ID)
    assert gated_off is None and idx_off is None and gated_on is not None


@pytest.mark.embed
def test_codex_delete_dangling_ref_degrades(live_store, codex_store):
    """10. deleting a codex entry leaves a dangling memory ref that degrades to no-op."""
    new_id = live_store.add("alpha", M1, occurred="2026-03-03")
    codex_store.add(CodexEntry(id=CODEX_ID, content=CODEX_PAYLOAD, index="network"))
    live_store.update_metadata("alpha", new_id, codex_refs=[CODEX_ID])
    codex_store.delete(CODEX_ID)
    out = recall(store=live_store, scopes=["alpha"], message="migrated off the legacy cluster",
                 top_k=5, relevance_threshold=0.3, codex_store=codex_store)
    assert codex_store.get(CODEX_ID) is None
    assert "migrated" in out.lower()
    assert "linked-references" not in out


@pytest.mark.embed
def test_inbound_ref_counts(live_store, codex_store):
    """11. inbound_ref_counts tallies anchors (orphan=0 warns, anchored=1)."""
    codex_store.add(CodexEntry(id="codex_orphan", content="nobody points here"))
    codex_store.add(CodexEntry(id="codex_anchored", content="one anchor"))
    live_store.add("alpha", "A prose anchor for the anchored entry.", codex_refs=["codex_anchored"])
    counts = {}
    for scope in live_store.list_scopes():
        for m in live_store.list_all(scope):
            for ref in m["metadata"].get("codex_refs", []) or []:
                counts[ref] = counts.get(ref, 0) + 1
    annotated = {e["id"]: e["inbound_refs"] for e in codex_store.inbound_ref_counts(counts)}
    assert annotated.get("codex_orphan") == 0
    assert annotated.get("codex_anchored") == 1


# ── SALIENCE (cold — pure logic) ────────────────────────────────────────────


def test_salience_set_clamps_and_marks_fired():
    """12. SalienceTracker.set clamps to [0,1] + marks fired (no first-fire re-trigger)."""
    tr = SalienceTracker(SalienceConfig())
    set_hi = tr.set("mem_x", 5.0)   # clamps to 1.0
    set_lo = tr.set("mem_y", -2.0)  # clamps to 0.0
    shipped = tr.gate("mem_x")      # took the diceroll path, not first-fire
    after = tr.current("mem_x")
    assert set_hi == 1.0 and set_lo == 0.0
    assert shipped and after < 1.0  # habituated → proves non-first branch
