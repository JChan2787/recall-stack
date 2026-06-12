"""
gate.py — conditional memory gate (time-windowed cross-memory dependency).

The shape:

  A memory **B** may carry a gate spec: it becomes eligible to ship ONLY inside a
  bounded turn-window opened by another memory **A** having actually shipped.

    A ships on turn X        → opens B's window [X+2, X+Y], inclusive both ends.
    B (gated on A) at turn T → ships iff  (T - X) ∈ [gap, window].
    Outside that window      → B is SUPPRESSED regardless of its own relevance.

  FILTER, never SUMMON: the gate is a pure VETO layered on top of the
  normal semantic+salience path. B must STILL match semantically AND win its
  salience dice to be a candidate; the gate only decides whether an
  already-qualified B is *allowed* to ship this turn. A firing never INJECTS B.

THE TWO CLOCKS ARE ONE. "What turn is it" is the salience
clock: `recall()` calls `recover_tick()` exactly once per normal typed message,
and the hook routes slash-commands / force-commands / oversized-pastes AWAY from
`/recall`, so those turns never tick. The turn definition ("only regular
user messages count") IS that cadence. So `TurnClock.tick()` is called in the
SAME place — once per `recall()` — and the gate reads `TurnClock.now()`. No second
clock that could drift from salience.

WHAT COUNTS AS A "ACTIVATING":
only a real SHIP. The activation is recorded at the post-rerank ship line in
recall() — i.e. A actually reached the assistant's context, having survived EVERY cut
(threshold, salience dice, AND the rerank keep-line). A retrieved-but-salience-
suppressed A does NOT open a window; neither does a rerank-cut one.

GATE ↔ SALIENCE ARE DECOUPLED: the gate decides *eligibility* (may
B be considered this turn?); salience decides *how often an eligible thing shows*.
The gate never touches salience state. Once B passes the gate, it's an ordinary
memory doing the ordinary salience dance — including habituating ("fired → rested")
by the standard rule when it ships. That's why these live in a separate object from
SalienceTracker: same tick, independent state.

STORAGE: in-memory only (like salience / force). The window state is session-scoped
and reset at SessionStart — a fresh session opens with no windows and turn 0. Lost
on restart = a SessionStart-equivalent reset, which is correct.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# The lead-in gap: B can NOT fire same-turn as A (offset 0 — only A fires on the
# turn it opens the window), but IS eligible the very NEXT user turn (offset 1).
# "A fires, next turn B is in play" (corrected from an earlier
# 2-turn gap, which inserted a confusing dead turn between A and B). A per-memory
# `gate_min_gap` overrides this; this is the default a memory inherits without one.
DEFAULT_MIN_GAP = 1


@dataclass(frozen=True)
class GateSpec:
    """
    A single memory's gate, resolved for a recall turn. `min_gap` and `window` are
    already coalesced (per-memory override ?? global default) by the caller, so the
    eligibility check here is pure arithmetic with no config lookup.

    gate_on: the memory ID of the gate-memory A. (Single-gate only for now.)
    min_gap: earliest in-window offset — B eligible no sooner than A_turn + min_gap.
    window:  latest in-window offset — B eligible no later than A_turn + window.
    """

    gate_on: str
    min_gap: int = DEFAULT_MIN_GAP
    window: int = 5


class GateTracker:
    """
    The conditional-gate session state: the turn clock + A's activation history +
    the eligibility check. One per running service, dropped + recreated at
    SessionStart (same lifecycle as SalienceTracker / ForceState).

    Two pieces of state:
      _turn:           the session turn counter. Starts at 0; `tick()` advances it.
                       Read by the gate as "the current turn". Same cadence as the
                       salience recovery tick (ticked once per recall()).
      _last_fired:     {mem_uid -> turn it last shipped}. Keyed by the STABLE
                       surrogate uid (NOT the content-hash), so gate_on — which
                       also references a uid — looks up the same key, and a window
                       survives an edit to A's text. Updated by `record_ship` on
                       EVERY shipped memory (cheap; only gate-memories are ever read
                       back, but recording all keeps the caller branch-free).
    """

    def __init__(self) -> None:
        self._turn: int = 0
        self._last_fired: dict[str, int] = {}
        # FLATTEN: {gate-memory A's uid -> the turn its open window ENDS
        # (X+Y, inclusive)}. A is salience-held at 0 for the window's life; this
        # records WHEN the time-based release fires. Release also happens early
        # when the gated B fires (the recall layer calls release_hold then). An A
        # absent from this map holds no window (released or never opened one).
        self._holds: dict[str, int] = {}

    # ── the clock (ticked once per recall(), beside salience.recover_tick) ──

    def tick(self) -> None:
        """Advance the session turn counter by one. Called exactly once per
        normal recall — the same event that ticks salience recovery, so the gate
        clock and the salience clock never diverge."""
        self._turn += 1

    def now(self) -> int:
        """The current session turn."""
        return self._turn

    # ── activation history (recorded AFTER the last cutting layer — the rerank
    # keep-line when one is configured) ──

    def record_ship(self, mem_uid: str) -> None:
        """
        Record that the memory with `mem_uid` actually SHIPPED on the current turn
        (a real ship is the only activation that opens a window — and
        "shipped" means it survived EVERY cut, rerank included: the ledger
        never records a fire the assistant didn't see). Keyed by the
        stable uid so the record survives a text edit to the memory.

        NOTE on re-fire: under the FLATTEN rule, a gate-memory A is held at
        salience 0 for its window's life, so A CANNOT re-fire mid-window — the
        old "overwrite = window slide" behavior is unreachable for a gate-memory.
        Overwriting still works for a NON-gate memory (harmless) and for A AFTER
        its hold releases (a genuine fresh window). The latest firing is the anchor.
        """
        self._last_fired[mem_uid] = self._turn

    def last_fired_turn(self, mem_uid: str) -> int | None:
        """The turn the memory with `mem_uid` last shipped, or None if not this session."""
        return self._last_fired.get(mem_uid)

    # ── FLATTEN holds: A is pinned at salience 0 for its window's life ──────

    def open_hold(self, a_uid: str, window_end_turn: int) -> None:
        """
        Record that gate-memory A (`a_uid`) is holding an open window that ENDS at
        `window_end_turn` (X+Y, inclusive). The recall layer pairs this with
        salience.hold(a_uid). Idempotent re-assert is fine (a still-open window
        re-opened on a later turn just refreshes its end — but under flatten A
        can't re-fire mid-hold, so in practice this is set once per window).
        """
        self._holds[a_uid] = window_end_turn

    def is_holding(self, a_uid: str) -> bool:
        """Is A currently flatten-holding a window open? (Read-back; tests.)"""
        return a_uid in self._holds

    def release_hold(self, a_uid: str) -> None:
        """Drop A's hold record (the recall layer pairs this with salience.release).
        Idempotent."""
        self._holds.pop(a_uid, None)

    def expired_holds(self) -> list[str]:
        """
        The uids of every A whose window has EXPIRED as of the current turn
        (current_turn > window_end). These get released this turn — B never showed
        inside the window, a fine FILTER-only outcome. The recall layer releases
        each (salience.release + release_hold).
        """
        return [a for a, end in self._holds.items() if self._turn > end]

    def active_holds(self) -> dict[str, int]:
        """{a_uid -> window_end_turn} for every currently-held window (inspection)."""
        return dict(self._holds)

    # ── the gate (eligibility veto for a candidate B) ──────────────────────

    def is_open(self, spec: GateSpec) -> bool:
        """
        Is gated-memory B (carrying `spec`) eligible to ship THIS turn?

        Open iff A has fired this session AND the current turn falls inside
        [A_turn + min_gap, A_turn + window], inclusive both ends. A never having
        fired → closed (no window was ever opened).

        This is the VETO: a True here means "the gate does not block B" — B still
        had to earn its place semantically + via salience to reach this check.
        """
        a_turn = self._last_fired.get(spec.gate_on)
        if a_turn is None:
            return False  # A never shipped this session → no window ever opened
        offset = self._turn - a_turn
        return spec.min_gap <= offset <= spec.window

    # ── inspection (the /gates endpoint; tests) ────────────────────────────

    def window_status(self, spec: GateSpec) -> dict:
        """
        A human/UI-readable view of B's window for inspection (the /gates endpoint
        and the memory-card Gate drawer). Surfaces the suppression so a gated-off
        memory never looks like a missing one (Guard-4).
        """
        a_turn = self._last_fired.get(spec.gate_on)
        if a_turn is None:
            return {
                "open": False,
                "reason": "gate memory has not fired this session",
                "gate_on": spec.gate_on,
                "current_turn": self._turn,
            }
        start, end = a_turn + spec.min_gap, a_turn + spec.window
        return {
            "open": start <= self._turn <= end,
            "gate_on": spec.gate_on,
            "a_fired_turn": a_turn,
            "window_start": start,
            "window_end": end,
            "current_turn": self._turn,
        }

    def snapshot(self) -> dict:
        """Full tracker state — for the /gates endpoint and tests."""
        return {"turn": self._turn, "last_fired": dict(self._last_fired)}
