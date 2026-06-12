"""
test_gate_identity.py — surrogate `mem_uid` identity + application-level
referential integrity for gate_on.

EMBED tier: MemoryStore.add/edit/move re-embed, so these hit 5559 (@pytest.mark.embed).
They prove:
  - a stable mem_uid is minted once at add() and SURVIVES edit_content's content-hash
    re-key (the whole reason the surrogate key exists — a gate_on must not dangle on
    an edit);
  - the uid resolver (uid → scope/content_hash) tracks edits/moves/deletes;
  - referential integrity at the write chokepoint: gate_on must point at a live uid,
    no self-gate, no cycles → ValueError;
  - the ON-DELETE policy surfaces dangling references (doesn't block, warns loud).
"""

from __future__ import annotations

import pytest

A_TEXT = "The team takes its coffee dark roast, black, two pots before noon."
A_TEXT_EDITED = "The team takes its coffee dark roast, black — three pots now, before noon."
B_TEXT = "The production deploy runs through the blue-green swap, never a direct push."
C_TEXT = "The staging environment resets its database every night at two in the morning."

SCOPE = "ident"


@pytest.mark.embed
def test_uid_minted_once_and_stable(live_store):
    """add() mints a mem_uid into metadata; it's a non-empty string, distinct per memory."""
    a_id = live_store.add(SCOPE, A_TEXT)
    b_id = live_store.add(SCOPE, B_TEXT)
    a_uid = live_store.uid_for(SCOPE, a_id)
    b_uid = live_store.uid_for(SCOPE, b_id)
    assert a_uid and isinstance(a_uid, str)
    assert b_uid and a_uid != b_uid


@pytest.mark.embed
def test_readd_identical_content_keeps_uid(live_store):
    """Re-adding identical content returns the same hash AND keeps the original uid
    (no second identity for the same content)."""
    a_id = live_store.add(SCOPE, A_TEXT)
    a_uid = live_store.uid_for(SCOPE, a_id)
    a_id2 = live_store.add(SCOPE, A_TEXT)  # dup
    assert a_id2 == a_id
    assert live_store.uid_for(SCOPE, a_id) == a_uid


@pytest.mark.embed
def test_uid_survives_content_edit(live_store):
    """THE point of the surrogate key: edit_content re-keys the content-hash, but the
    mem_uid rides forward unchanged — so a gate_on pointing at it never dangles."""
    a_id = live_store.add(SCOPE, A_TEXT)
    a_uid = live_store.uid_for(SCOPE, a_id)
    new_id = live_store.edit_content(SCOPE, a_id, A_TEXT_EDITED)
    assert new_id != a_id, "content edit should re-key the hash"
    assert live_store.uid_for(SCOPE, new_id) == a_uid, "uid changed on edit (surrogate key broken)"
    # The resolver follows the uid to the NEW content-hash.
    loc = live_store.resolve_uid(a_uid)
    assert loc == (SCOPE, new_id)


@pytest.mark.embed
def test_gate_on_survives_target_edit(live_store):
    """A gate_on referencing A's uid still resolves after A's TEXT is edited — the
    end-to-end dangling-pointer bug the surrogate key kills."""
    a_id = live_store.add(SCOPE, A_TEXT)
    a_uid = live_store.uid_for(SCOPE, a_id)
    live_store.add(SCOPE, B_TEXT, metadata={"gate_on": a_uid})
    # Edit A's text → A re-keys. B's gate_on (the uid) must still point at live A.
    new_a_id = live_store.edit_content(SCOPE, a_id, A_TEXT_EDITED)
    assert live_store.resolve_uid(a_uid) == (SCOPE, new_a_id)
    assert live_store.uid_exists(a_uid)


@pytest.mark.embed
def test_resolve_unknown_uid_is_none(live_store):
    live_store.add(SCOPE, A_TEXT)
    assert live_store.resolve_uid("not-a-real-uid") is None
    assert live_store.uid_exists("not-a-real-uid") is False


# ── referential integrity (the hand-rolled FK layer) ─────────────────────────


@pytest.mark.embed
def test_gate_on_dangling_target_rejected(live_store):
    """gate_on pointing at a uid no live memory carries → ValueError at write time."""
    with pytest.raises(ValueError, match="unknown mem_uid"):
        live_store.add(SCOPE, B_TEXT, metadata={"gate_on": "ghost-uid"})


@pytest.mark.embed
def test_self_gate_rejected_via_meta_edit(live_store):
    """A memory cannot gate on itself — update_metadata rejects gate_on == own uid."""
    a_id = live_store.add(SCOPE, A_TEXT)
    a_uid = live_store.uid_for(SCOPE, a_id)
    with pytest.raises(ValueError, match="self-gate"):
        live_store.update_metadata(SCOPE, a_id, gate_on=a_uid)


@pytest.mark.embed
def test_cycle_rejected(live_store):
    """A→B→A is rejected. Build A gated-on-nothing, B gated-on-A, then try to gate A on B."""
    a_id = live_store.add(SCOPE, A_TEXT)
    a_uid = live_store.uid_for(SCOPE, a_id)
    b_id = live_store.add(SCOPE, B_TEXT, metadata={"gate_on": a_uid})  # B → A (fine)
    b_uid = live_store.uid_for(SCOPE, b_id)
    with pytest.raises(ValueError, match="cycle"):
        live_store.update_metadata(SCOPE, a_id, gate_on=b_uid)  # A → B closes the cycle


@pytest.mark.embed
def test_valid_gate_edge_accepted_and_clearable(live_store):
    """A live, acyclic, non-self gate_on is accepted; gate_on='' clears it (ungated)."""
    a_id = live_store.add(SCOPE, A_TEXT)
    a_uid = live_store.uid_for(SCOPE, a_id)
    b_id = live_store.add(SCOPE, B_TEXT)
    assert live_store.update_metadata(SCOPE, b_id, gate_on=a_uid, gate_window=4) is True
    rows = {m["id"]: m for m in live_store.list_all(SCOPE)}
    assert rows[b_id]["metadata"]["gate_on"] == a_uid
    assert rows[b_id]["metadata"]["gate_window"] == 4
    # Clear it.
    live_store.update_metadata(SCOPE, b_id, gate_on="")
    rows = {m["id"]: m for m in live_store.list_all(SCOPE)}
    assert not rows[b_id]["metadata"].get("gate_on")


@pytest.mark.embed
def test_gate_window_min_validated(live_store):
    """Negative windows raise. NOTE: 0 no longer raises — it CLEARS the
    override (the floor's 0-clears idiom; see test_gate_window_zero_clears_override).
    This test originally asserted 0 raises; that was the earlier contract."""
    a_id = live_store.add(SCOPE, A_TEXT)
    a_uid = live_store.uid_for(SCOPE, a_id)
    b_id = live_store.add(SCOPE, B_TEXT, metadata={"gate_on": a_uid})
    with pytest.raises(ValueError, match="gate_window must be"):
        live_store.update_metadata(SCOPE, b_id, gate_window=-3)


@pytest.mark.embed
def test_gate_window_zero_clears_override(live_store):
    """The 0-clears idiom, one drawer over: gate_window=0 removes the
    per-memory override WITHOUT touching the gate edge. Before this, the wire's
    None meant 'untouched', so a saved override could only be shed by clearing the
    WHOLE gate (losing gate_on too)."""
    a_id = live_store.add(SCOPE, A_TEXT)
    a_uid = live_store.uid_for(SCOPE, a_id)
    b_id = live_store.add(SCOPE, B_TEXT)
    live_store.update_metadata(SCOPE, b_id, gate_on=a_uid, gate_window=7)
    rows = {m["id"]: m for m in live_store.list_all(SCOPE)}
    assert rows[b_id]["metadata"]["gate_window"] == 7
    # Clear ONLY the window — surgical: the gate edge survives.
    assert live_store.update_metadata(SCOPE, b_id, gate_window=0) is True
    rows = {m["id"]: m for m in live_store.list_all(SCOPE)}
    assert rows[b_id]["metadata"].get("gate_window") is None
    assert rows[b_id]["metadata"]["gate_on"] == a_uid
    # And the resolver side agrees: A's flatten-hold length falls back to the
    # global default, not the cleared 7.
    assert live_store.max_window_for_target(a_uid, default_window=5) == 5


# ── ON-DELETE policy: surface dangling, don't block ──────────────────────────


@pytest.mark.embed
def test_referencing_gates_lists_dependents(live_store):
    a_id = live_store.add(SCOPE, A_TEXT)
    a_uid = live_store.uid_for(SCOPE, a_id)
    b_id = live_store.add(SCOPE, B_TEXT, metadata={"gate_on": a_uid})
    b_uid = live_store.uid_for(SCOPE, b_id)
    assert live_store.referencing_gates(a_uid) == [b_uid]
    assert live_store.referencing_gates(b_uid) == []  # B gates nobody


@pytest.mark.embed
def test_delete_target_does_not_block_and_dangles(live_store, caplog):
    """Deleting gate-target A is ALLOWED (not blocked) but warns; B's gate_on then
    resolves to None (dangling) — surfaced, never silent."""
    import logging
    a_id = live_store.add(SCOPE, A_TEXT)
    a_uid = live_store.uid_for(SCOPE, a_id)
    live_store.add(SCOPE, B_TEXT, metadata={"gate_on": a_uid})
    with caplog.at_level(logging.WARNING):
        assert live_store.delete(SCOPE, a_id) is True  # NOT blocked
    assert "DANGLE" in caplog.text or "dangle" in caplog.text.lower()
    assert live_store.resolve_uid(a_uid) is None, "deleted A's uid still resolves"


@pytest.mark.embed
def test_gate_target_uids_and_max_window(live_store):
    """gate_target_uids collects all gate_on targets; max_window_for_target takes the
    widest dependent window (the flatten hold length)."""
    a_id = live_store.add(SCOPE, A_TEXT)
    a_uid = live_store.uid_for(SCOPE, a_id)
    live_store.add(SCOPE, B_TEXT, metadata={"gate_on": a_uid, "gate_window": 4})
    live_store.add(SCOPE, C_TEXT, metadata={"gate_on": a_uid, "gate_window": 9})
    assert live_store.gate_target_uids() == {a_uid}
    assert live_store.max_window_for_target(a_uid, default_window=5) == 9  # widest dependent


@pytest.mark.embed
def test_max_window_override_below_default_shortens_hold(live_store):
    """Caught live twice (hold 10 vs window_end 8): the
    max() must range over the DEPENDENTS ONLY, so a sole dependent whose override
    is BELOW the global default shortens A's flatten-hold to match its window."""
    a_id = live_store.add(SCOPE, A_TEXT)
    a_uid = live_store.uid_for(SCOPE, a_id)
    live_store.add(SCOPE, B_TEXT, metadata={"gate_on": a_uid, "gate_window": 3})
    assert live_store.max_window_for_target(a_uid, default_window=5) == 3
    # A second dependent WITHOUT an override resolves to the default → it wins
    # the max again (None-resolves-to-default is unchanged by this fix).
    live_store.add(SCOPE, C_TEXT, metadata={"gate_on": a_uid})
    assert live_store.max_window_for_target(a_uid, default_window=5) == 5
