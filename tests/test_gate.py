"""
test_gate.py — conditional memory gate engine (the GateTracker).

ALL COLD: the GateTracker is pure turn-arithmetic — no embed, no store. The
recall-integration tests (gate veto through recall()) live in test_gate_recall.py
and carry @pytest.mark.embed. This file pins the four design-walkthrough
scenarios + the boundary cases.
"""

from __future__ import annotations

from src.gate import DEFAULT_MIN_GAP, GateSpec, GateTracker


def _spec(gate_on="A", min_gap=DEFAULT_MIN_GAP, window=5) -> GateSpec:
    return GateSpec(gate_on=gate_on, min_gap=min_gap, window=window)


# ── clock ───────────────────────────────────────────────────────────────────


def test_clock_starts_at_zero():
    assert GateTracker().now() == 0


def test_tick_advances_one_per_call():
    g = GateTracker()
    g.tick()
    g.tick()
    assert g.now() == 2


# ── activation history ────────────────────────────────────────────────────────


def test_record_ship_stamps_current_turn():
    g = GateTracker()
    g.tick()  # turn 1
    g.tick()  # turn 2
    g.record_ship("A")
    assert g.last_fired_turn("A") == 2


def test_unfired_memory_has_no_last_turn():
    assert GateTracker().last_fired_turn("A") is None


# ── the gate: window math, inclusive both ends ────────────────────────────────


def test_a_never_fired_window_closed():
    """A never shipped → no window ever opened → B suppressed."""
    g = GateTracker()
    for _ in range(10):
        g.tick()
    assert g.is_open(_spec()) is False


def test_same_turn_as_a_suppressed():
    """B can NOT fire the same turn A fires (offset 0 < min_gap) — only A on turn X.
    True at the default gap=1 AND any larger gap."""
    g = GateTracker()
    g.tick()  # turn 1
    g.record_ship("A")  # A fired turn 1
    assert g.is_open(_spec()) is False  # offset 0, default gap 1


def test_next_turn_opens_default_gap():
    """DEFAULT gap=1 (a deliberate design ruling): the turn IMMEDIATELY after A is
    OPEN (offset 1 == gap). 'A fires, next turn B is eligible' — no dead middle turn."""
    g = GateTracker()
    g.tick()
    g.record_ship("A")  # A fired turn 1, window [2, 6] at default gap 1
    g.tick()  # turn 2, offset 1 == min_gap → OPEN
    assert g.is_open(_spec()) is True


def test_gap_two_still_suppresses_next_turn():
    """An EXPLICIT per-memory gap=2 still skips the immediately-following turn
    (offset 1 < 2) — the override path is preserved even though the default moved."""
    g = GateTracker()
    g.tick()
    g.record_ship("A")  # A fired turn 1
    g.tick()  # turn 2, offset 1
    assert g.is_open(_spec(min_gap=2)) is False
    g.tick()  # turn 3, offset 2 == gap → open
    assert g.is_open(_spec(min_gap=2)) is True


def test_earliest_eligible_turn_opens_explicit_gap():
    """offset == min_gap is the first OPEN turn (inclusive lower bound), shown with
    an explicit gap=2 so the boundary is unambiguous."""
    g = GateTracker()
    g.tick()
    g.record_ship("A")  # A turn 1
    g.tick()  # turn 2, offset 1 — closed at gap 2
    g.tick()  # turn 3, offset 2 — OPEN (== gap 2)
    assert g.is_open(_spec(min_gap=2)) is True


def test_window_end_inclusive():
    """offset == window (X+Y) is still OPEN — inclusive upper bound (by design)."""
    g = GateTracker()
    g.tick()
    g.record_ship("A")  # A turn 1
    for _ in range(5):
        g.tick()  # advance to turn 6, offset 5 == window
    assert g.now() == 6
    assert g.is_open(_spec()) is True  # offset 5 == window → open


def test_post_window_closed():
    """offset == window + 1 (X+Y+1) is CLOSED."""
    g = GateTracker()
    g.tick()
    g.record_ship("A")  # A turn 1
    for _ in range(6):
        g.tick()  # turn 7, offset 6 > window 5
    assert g.is_open(_spec()) is False


# ── the four design-walkthrough scenarios ────────────────────────────────────


def test_scenario_in_window_a_silent_b_eligible():
    """In-window, A silent: B stays eligible — A need not re-fire, window stands."""
    g = GateTracker()
    g.tick()
    g.record_ship("A")  # A turn 1, window [3, 6]
    g.tick()  # 2
    g.tick()  # 3 — open
    g.tick()  # 4 — still open, A has not re-fired
    assert g.is_open(_spec()) is True


def test_scenario_window_slides_on_a_refire():
    """In-window A re-fires (B silent): window re-anchors to the new A turn. Pins an
    explicit gap=2 so the slide offsets are unambiguous (the slide mechanic is the
    same at any gap; this is pure re-anchor arithmetic, not a gap test)."""
    g = GateTracker()
    g.tick()
    g.record_ship("A")  # A turn 1, window [3, 6] at gap 2
    g.tick()  # 2
    g.tick()  # 3
    g.tick()  # 4 — A re-fires here, in-window
    g.record_ship("A")  # slide: new A turn 4, window now [6, 9]
    assert g.last_fired_turn("A") == 4
    # turn 4 itself: offset 0 → closed (the slide pushed eligibility later)
    assert g.is_open(_spec(min_gap=2)) is False
    g.tick()  # 5, offset 1 — closed
    assert g.is_open(_spec(min_gap=2)) is False
    g.tick()  # 6, offset 2 — open again under the slid window
    assert g.is_open(_spec(min_gap=2)) is True


def test_scenario_quick_refire_pushes_b_later():
    """A re-fires at X+1 → B's earliest-eligible moves later (explicit gap=2)."""
    g = GateTracker()
    g.tick()
    g.record_ship("A")  # A turn 1
    g.tick()  # 2 — A re-fires at X+1
    g.record_ship("A")  # anchor now turn 2, window [4, 7] at gap 2
    g.tick()  # 3, offset 1 — closed
    assert g.is_open(_spec(min_gap=2)) is False
    g.tick()  # 4, offset 2 — open
    assert g.is_open(_spec(min_gap=2)) is True


def test_scenario_both_fire_same_turn_slides_for_future():
    """A re-fires AND B fires same turn: B already shipped this turn (gate was open
    from the prior anchor); recording A's ship slides the window for FUTURE B.
    Explicit gap=2 for clean offsets."""
    g = GateTracker()
    g.tick()
    g.record_ship("A")  # A turn 1, window [3, 6] at gap 2
    g.tick()  # 2
    g.tick()  # 3 — open; B is eligible THIS turn
    assert g.is_open(_spec(min_gap=2)) is True
    # both fire this turn: B ships (gate open), A re-fires → slide
    g.record_ship("A")  # A re-anchors to turn 3, window now [5, 8]
    g.record_ship("B")  # B's own ship recorded (B may itself gate something later)
    assert g.last_fired_turn("A") == 3
    g.tick()  # 4, offset 1 — closed under slid window
    assert g.is_open(_spec(min_gap=2)) is False


# ── per-memory override vs default ────────────────────────────────────────────


def test_default_min_gap_constant():
    """Default lead-in gap is 1 (design ruling): B eligible the turn after A, not two."""
    assert DEFAULT_MIN_GAP == 1


def test_per_memory_window_override():
    """A short per-memory window closes sooner than a long one, same A firing."""
    g = GateTracker()
    g.tick()
    g.record_ship("A")  # A turn 1
    for _ in range(3):
        g.tick()  # turn 4, offset 3
    assert g.is_open(_spec(window=5)) is True   # offset 3 ≤ 5 → open
    assert g.is_open(_spec(window=2)) is False  # offset 3 > 2 → closed


# ── inspection ────────────────────────────────────────────────────────────────


def test_window_status_unfired():
    st = GateTracker().window_status(_spec())
    assert st["open"] is False
    assert "not fired" in st["reason"]


def test_window_status_reports_bounds():
    g = GateTracker()
    g.tick()
    g.record_ship("A")  # turn 1
    g.tick()
    g.tick()  # turn 3
    st = g.window_status(_spec(min_gap=2))  # explicit gap 2, window 5 → bounds [3, 6]
    assert st == {
        "open": True,
        "gate_on": "A",
        "a_fired_turn": 1,
        "window_start": 3,
        "window_end": 6,
        "current_turn": 3,
    }


# ── FLATTEN holds (A pinned for the window's life) ────────────────────────────
# NOTE on the slide tests above: they pin the PURE tracker arithmetic — record_ship
# overwriting IS a slide at the data-structure level. Under FLATTEN, a gate-memory A
# is salience-held at 0 for its window, so it CANNOT re-fire mid-window and the
# overwrite is unreachable for a held A (proven through real recall in
# test_gate_recall.py). The cold arithmetic stays valid as the underlying mechanism.


def test_open_hold_recorded():
    g = GateTracker()
    g.tick()  # turn 1
    g.open_hold("A", window_end_turn=6)
    assert g.is_holding("A") is True
    assert g.active_holds() == {"A": 6}


def test_release_hold_clears():
    g = GateTracker()
    g.open_hold("A", window_end_turn=6)
    g.release_hold("A")
    assert g.is_holding("A") is False
    assert g.active_holds() == {}


def test_release_hold_idempotent():
    g = GateTracker()
    g.release_hold("never-held")  # no-op, no error
    assert g.is_holding("never-held") is False


def test_expired_holds_at_and_after_end():
    """A hold expires the turn AFTER its window_end (current_turn > end)."""
    g = GateTracker()
    g.open_hold("A", window_end_turn=3)
    for _ in range(3):
        g.tick()  # turn 3 == window_end → NOT yet expired (inclusive end)
    assert g.expired_holds() == []
    g.tick()  # turn 4 > 3 → expired
    assert g.expired_holds() == ["A"]


def test_expired_holds_excludes_open_window():
    g = GateTracker()
    g.open_hold("A", window_end_turn=10)
    for _ in range(5):
        g.tick()  # turn 5 < 10 → still open
    assert g.expired_holds() == []
