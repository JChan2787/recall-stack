"""
test_gate_recall.py — gate VETO + FLATTEN through the live recall() pipeline.

EMBED tier: these drive real semantic matches, so they hit the embed server and
carry @pytest.mark.embed (skipped by `-m "not embed"` / when 5559 is down). The
pure turn-arithmetic of the GateTracker is covered cold in test_gate.py; this file
proves the veto + flatten wire into recall() correctly:
  - closed window suppresses a relevant B, open window ships it, suppression notice fires;
  - gate_on references A's STABLE mem_uid (surrogate identity) — not the
    content-hash, so the fixture resolves the uid via store.uid_for;
  - the FLATTEN rule: when A opens B's window, A is held at salience 0 for
    the window's life — A cannot re-fire / slide, and the hold releases when B
    fires or the window expires.
"""

from __future__ import annotations

import pytest

from src.gate import GateTracker
from src.recall import recall
from src.salience import SalienceConfig, SalienceTracker

SCOPE = "verifygate"


@pytest.fixture
def gated_corpus(live_store, require_embed):
    """
    A store with a gate-memory A and a gated memory B, on DISTINCT topics so each
    is matched only by its own query (no cross-contamination of the semantic hit).

    A: coffee preference.  B: a gated note about the deploy command, gated on A.

    B's gate_on is A's STABLE mem_uid (resolved via uid_for), NOT A's
    content-hash — the surrogate identity that survives A's text edits. Returns
    a_uid so tests can assert the gate's uid-keyed activation history.
    """
    a_text = "The team takes its coffee as dark roast, black, no sugar, two pots before noon."
    a_id = live_store.add(SCOPE, a_text, occurred="2026-01-10")
    a_uid = live_store.uid_for(SCOPE, a_id)

    b_text = "The production deploy runs through the blue-green swap script, never a direct push."
    # Gap is FIXED at 1 (design ruling — not a per-memory field); only gate_window is a
    # dial. Window 5 → B eligible on [X+1, X+5].
    b_id = live_store.add(
        SCOPE,
        b_text,
        occurred="2026-01-11",
        metadata={"gate_on": a_uid, "gate_window": 5},
    )

    a_query = "how does the team like its coffee"
    b_query = "how do we ship the production deploy"
    return live_store, a_id, b_id, a_uid, a_query, b_query


# NOTE: an earlier "neutral filler" string was removed. In this tiny
# compressed-distance corpus no short string is truly neutral — garbage tokens
# still sit ~0.62-0.67, under the 0.7 cutoff, so a "filler" turn actually matches
# B and (at the fixed gap=1) fires it early. Tests now query B directly on the turn
# they mean to test, or drive gate.tick() to isolate the clock.


def _recall(store, query, gate, salience=None):
    return recall(
        store, [SCOPE], query, top_k=5, relevance_threshold=0.3,
        salience=salience, gate=gate, gate_default_window=5,
    )


def _sal():
    """A real salience tracker — the in-window tests run with salience ON, the
    real-system configuration (the FLATTEN hold IS a salience mechanism, so it
    only exists when salience is on). Seeded for reproducibility."""
    import random
    random.seed(0)
    return SalienceTracker(SalienceConfig(floor=0.1, decay=0.5, recovery=0.1))


@pytest.mark.embed
def test_gated_b_suppressed_when_a_never_fired(gated_corpus):
    """B is relevant but A never fired → window never opened → B suppressed. B is the
    ONLY relevant memory, so suppressing it empties the <memories> block — and by
    design the suppression notice does NOT fire above an empty block
    (no memories to call 'partial'; narrating empty space is a token waste). The gate
    VETO is what this test guards; the no-notice-on-empty is the companion behavior."""
    store, a_id, b_id, a_uid, a_query, b_query = gated_corpus
    gate = GateTracker()
    out = _recall(store, b_query, gate, salience=_sal())  # ask for B; A has never shipped
    assert "blue-green swap" not in out, "gated B shipped with no A activation"
    assert "<memories>" not in out, "no memory survived → the <memories> block is empty"
    assert "sampled view" not in out, "suppression notice fired above an empty block (regression)"


@pytest.mark.embed
def test_a_is_held_at_zero_for_window_life(gated_corpus):
    """FLATTEN: after A opens B's window, A is held airtight at salience 0 and the
    gate records the hold — A cannot re-fire even when its own query re-matches."""
    store, a_id, b_id, a_uid, a_query, b_query = gated_corpus
    gate = GateTracker()
    sal = _sal()
    _recall(store, a_query, gate, salience=sal)  # turn 0: A fires → window opens → A held
    assert gate.is_holding(a_uid), "A's window-hold was not recorded on the gate"
    assert sal.is_held(a_id), "A was not salience-held at 0 after opening the window"
    # Re-ask A's own query while held — A must NOT re-fire (held returns False).
    out = _recall(store, a_query, gate, salience=sal)  # turn 1, A re-matches but is held
    assert "dark roast" not in out, "A re-fired despite being flatten-held at 0"
    assert gate.last_fired_turn(a_uid) == 0, "A's activation turn moved — the window slid"


@pytest.mark.embed
def test_hold_releases_when_b_fires(gated_corpus):
    """FLATTEN release path #1: B firing inside the window releases A's hold early,
    so A can fire again afterward. At the fixed gap=1, B is eligible the very next
    turn after A — no filler needed (and a filler would itself pull B early in this
    compressed-distance corpus)."""
    store, a_id, b_id, a_uid, a_query, b_query = gated_corpus
    gate = GateTracker()
    sal = _sal()
    _recall(store, a_query, gate, salience=sal)        # turn 0: A fires, held; window [1, 5]
    out = _recall(store, b_query, gate, salience=sal)  # turn 1: offset 1 → B fires in-window
    assert "blue-green swap" in out
    assert not gate.is_holding(a_uid), "A's hold was not released when B fired"
    assert not sal.is_held(a_id), "A's salience hold was not lifted when B fired"


@pytest.mark.embed
def test_gated_b_suppressed_post_window(gated_corpus):
    """Past X+Y the window closes → B suppressed again.

    The clock is driven with gate.tick() rather than semantic fillers ON PURPOSE:
    in this tiny corpus under the live model's COMPRESSED distance band
    (even garbage tokens sit ~0.62-0.67, under the 0.7 cutoff), any
    semantic filler ALSO matches B, and B legitimately fires the moment its window
    opens — which is correct flatten behavior (B fired → release A), but it means a
    pure "B never fires, window just expires" scenario can't be reached via fillers
    here. Driving the gate clock isolates the EXPIRY-release arithmetic from that
    loose-match interaction (the same isolation discipline the cold salience tests
    use). The B-fired-release path has its own test (test_hold_releases_when_b_fires)."""
    store, a_id, b_id, a_uid, a_query, b_query = gated_corpus
    gate = GateTracker()
    sal = _sal()
    _recall(store, a_query, gate, salience=sal)  # turn 0: A ships, window [1, 5], A held
    assert gate.last_fired_turn(a_uid) == 0
    assert gate.is_holding(a_uid), "A should be held right after opening the window"
    for _ in range(7):  # run the clock to turn 8 (> window_end 5) WITHOUT a recall
        gate.tick()
    out = _recall(store, b_query, gate, salience=sal)  # turn 8: offset 8 > window 5
    assert "blue-green swap" not in out, "B shipped after its window expired"
    # B was the only relevant memory → suppressing it empties <memories> → no suppression
    # notice above an empty block (by design). The expiry arithmetic is what
    # this test guards, not the suppression notice.
    assert "<memories>" not in out, "no memory survived → the <memories> block is empty"
    assert "sampled view" not in out, "suppression notice fired above an empty block (regression)"
    # The window expired (turn > X+Y) → A's hold released at the top of this recall.
    assert not gate.is_holding(a_uid), "A's hold survived past its window expiry"
    assert not sal.is_held(a_id), "A's salience hold survived past window expiry"


@pytest.mark.embed
def test_ungated_memory_unaffected_by_gate(gated_corpus):
    """A (ungated) ships normally whether or not a gate tracker is present."""
    store, a_id, b_id, a_uid, a_query, b_query = gated_corpus
    gate = GateTracker()
    out = _recall(store, a_query, gate, salience=_sal())
    assert "dark roast" in out, "an ungated memory was wrongly gate-suppressed"


@pytest.mark.embed
def test_a_activation_recorded_on_ship(gated_corpus):
    """A real ship records A's activation turn UNDER ITS UID (the Q2 ship-is-
    activation contract + the surrogate-identity keying)."""
    store, a_id, b_id, a_uid, a_query, b_query = gated_corpus
    gate = GateTracker()
    _recall(store, a_query, gate, salience=_sal())
    assert gate.last_fired_turn(a_uid) == 0, "A's ship was not recorded under its uid at fire turn"
    assert gate.last_fired_turn(a_id) is None, "A's activation was keyed by content-hash, not uid"


@pytest.mark.embed
def test_default_gap_one_b_eligible_next_turn(live_store, require_embed):
    """DEFAULT gap=1 (design ruling): A fires turn 0, B is eligible the VERY NEXT turn
    (turn 1) — no dead middle turn. Built WITHOUT a per-memory gate_min_gap so it
    inherits the default. This is the 'A fires, next turn B is ready' behavior."""
    a_text = "The team takes its coffee as dark roast, black, no sugar, two pots before noon."
    a_id = live_store.add(SCOPE, a_text, occurred="2026-01-10")
    a_uid = live_store.uid_for(SCOPE, a_id)
    b_text = "The production deploy runs through the blue-green swap script, never a direct push."
    # NO gate_min_gap → inherits DEFAULT_MIN_GAP (1).
    live_store.add(SCOPE, b_text, occurred="2026-01-11", metadata={"gate_on": a_uid})
    a_query = "how does the team like its coffee"
    b_query = "how do we ship the production deploy"

    gate = GateTracker()
    sal = _sal()
    _recall(live_store, a_query, gate, salience=sal)        # turn 0: A fires, opens window
    out = _recall(live_store, b_query, gate, salience=sal)  # turn 1: offset 1 == default gap → OPEN
    assert "blue-green swap" in out, "B not eligible the turn after A at the default gap=1"


@pytest.mark.embed
def test_dangling_gate_surfaces_b_as_ungated(gated_corpus):
    """The ON-DELETE policy: if gate-memory A is DELETED, B's gate_on
    dangles → B reverts to a NORMAL ungated memory and ships on its own relevance,
    rather than staying permanently suppressed. Self-healed at recall, no write."""
    store, a_id, b_id, a_uid, a_query, b_query = gated_corpus
    gate = GateTracker()
    # Sanity: with A alive and never fired, B is gate-suppressed.
    pre = _recall(store, b_query, gate, salience=_sal())
    assert "blue-green swap" not in pre, "precondition: gated B should be suppressed"
    # Delete A → B's gate_on now dangles.
    assert store.delete(SCOPE, a_id) is True
    assert store.resolve_uid(a_uid) is None
    # B now ships as a regular memory (gate ignored — its target is gone).
    gate2 = GateTracker()
    out = _recall(store, b_query, gate2, salience=_sal())
    assert "blue-green swap" in out, "dangling B was not surfaced as an ungated memory"


@pytest.mark.embed
def test_gate_and_salience_compose(gated_corpus):
    """Gate + salience together: A ships (first-fire deterministic) and opens the
    window; B is eligible the next turn (gap 1) and ships through BOTH gates (its own
    first-fire is deterministic). No filler turn — at gap=1 the next turn IS B's."""
    store, a_id, b_id, a_uid, a_query, b_query = gated_corpus
    gate = GateTracker()
    sal = SalienceTracker(SalienceConfig(floor=0.1, decay=0.5, recovery=0.1))
    out1 = _recall(store, a_query, gate, salience=sal)  # turn 0: A first-fire ships, window [1,5]
    assert "dark roast" in out1
    out2 = _recall(store, b_query, gate, salience=sal)  # turn 1: offset 1 → B first-fire ships
    assert "blue-green swap" in out2, "B blocked despite open window + first-fire salience"
