"""
salience.py — the anti-clutter salience-decay layer (Phase 3.5).

The problem: pure query-time RAG conflates
*match* with *ship*. A memory that matches the query is injected EVERY time the
user's prose drifts near it → the same high-relevance memories re-inject over and
over → context clutter. Plain version: "let me read this file once, then DON'T
re-read it every message until enough has passed."

The mechanism: a per-entry salience `s ∈ [0,1]` (init 1.0) decouples *did it
match?* from *do we ship it?* by a Bernoulli gate between match and injection —
habituation-with-recovery (neuro/RL), as a dice roll.

  ON a MATCH this turn:
    - first time this entry fires THIS SESSION → ship DETERMINISTICALLY, then
      drop to s_floor. (Trap 2: a probabilistic gate must NEVER withhold a
      memory the very first time it's relevant — the worst failure for a memory
      system. The dice govern only RE-activation.)
    - otherwise → ship iff rand() < s. On ship, habituate: s ← max(s_floor,
      s·decay). A match that does NOT ship costs nothing (never "shipped up").

  PER USER MESSAGE (one UserPromptSubmit tick — NOT per agent turn/tool call;
  the hook only fires on user-typed messages, so salience can only change there):
    - every entry recovers: s ← min(1.0, s + recovery).

  AT SessionStart: reset (handled by the caller dropping this whole object).

The four guardrails (the naive "floor to 0, dice everything" version bites):
  1. Starving the live topic → s_floor > 0 (a just-shipped entry keeps a nonzero
     re-surface chance, so an active back-and-forth isn't dice-blocked).
  2. False-negative on FIRST ask → first activation per session is DETERMINISTIC.
  3. Ambiguous clock → tick per USER message only.
  4. Silent filtering → the CALLER announces (a sampled view) when this
     gate actually suppressed something. A suppression the user can't see is
     invisible filtering — exactly what a memory system must never do silently.

STORAGE: in-memory only (service RAM). Salience is fast-changing (drops per ship,
recovers per message) and the design resets it at SessionStart anyway, so
persisting it would be hot-path disk I/O fighting the spec. Lost on restart = a
SessionStart-equivalent reset, which is correct.

Randomness: plain `random.random()` — this is a normal long-running Python
service process, where an unseeded global RNG is appropriate.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SalienceConfig:
    """
    Salience tuning knobs. Defaults are a STARTING curve — NOT gospel.
    Calibrate by instrumentation over real sessions, not up front.

    floor:    s_floor — the lowest salience can decay to. > 0 so a just-shipped
              entry keeps a re-surface chance within a topic-burst (Guard 1).
    decay:    multiplier applied to s on each (non-first) ship. < 1 habituates
              down; the floor caps how low.
    recovery: added to s per user message (linear recovery). Larger = recovers
              faster. With floor=0.1, recovery=0.1 → ~coin-flip at ~4-5 messages
              since last ship, ~fully recovered by ~9.
    """

    floor: float = 0.1
    decay: float = 0.5
    recovery: float = 0.1


class SalienceTracker:
    """
    In-memory salience state for one session. One tracker per running service
    (dropped + recreated at SessionStart for the reset).

    Keys are opaque stable strings — memory IDs (content-hash) and Codex entry
    IDs share one namespace here; collisions are impossible (Codex IDs are
    `codex_*` prose slugs, memory IDs are 64-hex SHA-256). The caller decides
    what to track.
    """

    def __init__(self, config: SalienceConfig | None = None):
        self._cfg = config or SalienceConfig()
        # id -> current salience. Absent = never seen = full salience (1.0),
        # and the first gate() on it is the deterministic first-fire.
        self._salience: dict[str, float] = {}
        # ids that have fired AT LEAST ONCE this session (the first-fire guard).
        self._fired: set[str] = set()
        # FLATTEN: ids HELD at 0, airtight. A held id cannot ship and does
        # NOT recover (recover_tick skips it) — distinct from a floor-decayed id,
        # which keeps a small re-fire chance and climbs back. The gate holds a
        # gate-memory A for its window's life so A cannot re-fire / slide the window
        # (the accepted gate→salience coupling). Release returns A to normal
        # recovery from 0. floor=0.1 would leak ~10%/turn; the hold is hard 0.
        self._held: set[str] = set()

    # ── the gate (called per matched entry, in the recall path) ────────────
    # The DECISION and the COST are split.
    # roll() decides at the dice line (pure read, no mutation); commit_ship()
    # pays at the ACTUAL ship line — after the rerank keep-line — so an entry
    # the reranker cuts is never charged for an appearance that never happened
    # ("got tired" == "the assistant actually saw it", the same contract the gate
    # ledger follows). gate() remains the one-shot composition for
    # call sites that ARE the ship line (the Codex path, which gates after the
    # rerank cut already).

    def roll(self, entry_id: str) -> bool:
        """
        The DECISION half: would this MATCHED entry ship this turn? Pure read —
        consumes one random draw for a re-fire, but mutates NOTHING (no
        first-fire consumption, no habituation). The caller pairs every kept
        entry with commit_ship() at the actual ship line.

        - HELD (gate flatten) → NEVER ships, and does NOT consume the
          first-fire guard (a held entry is muzzled, not spent — when released it
          recovers from 0 and re-fires normally, but it was never "first-fired"
          while held). The hold is the airtight 0 the gate pins A to.
        - Never fired this session → True (Trap 2: the first fire is
          deterministic; the guard is consumed by commit_ship, not here — a
          rolled-but-rerank-cut entry keeps its honest first-fire ahead of it).
        - Subsequent → rand() < s.
        """
        if entry_id in self._held:
            return False  # airtight: a held entry cannot ship this (or any held) turn
        if entry_id not in self._fired:
            return True
        return random.random() < self._salience.get(entry_id, 1.0)

    def commit_ship(self, entry_id: str) -> None:
        """
        The COST half: the entry ACTUALLY shipped (survived every cut, the rerank
        keep-line included) — now consume the first-fire guard / habituate. Pairs
        1:1 with a True roll() this turn; calling it for an entry that didn't
        ship is exactly the phantom charge the split exists to prevent.

        - First ship this session → mark fired, drop to floor (Trap 2's price:
          the NEXT same-topic re-ask is gated, not re-shipped for free).
        - Subsequent ship → habituate s ← max(floor, s·decay).
        """
        cfg = self._cfg
        if entry_id not in self._fired:
            self._fired.add(entry_id)
            self._salience[entry_id] = cfg.floor
            return
        s = self._salience.get(entry_id, 1.0)
        self._salience[entry_id] = max(cfg.floor, s * cfg.decay)

    def gate(self, entry_id: str) -> bool:
        """
        Decide whether a MATCHED entry ships this turn, and update its salience —
        the one-shot roll()+commit_ship() composition, byte-identical to the
        pre-split contract (same single random draw, same mutations). For call
        sites where the decision line IS the ship line (the Codex path runs
        after the rerank cut). The memory path uses the split pair instead.

        Returns True (ship) / False (suppress this turn — costs the entry
        nothing; a non-shipped match is never habituated).
        """
        if self.roll(entry_id):
            self.commit_ship(entry_id)
            return True
        return False

    # ── the recovery tick (called ONCE per user message) ───────────────────

    def recover_tick(self) -> None:
        """
        Recover every tracked entry toward 1.0 by `recovery`. Called exactly once
        per user message (the UserPromptSubmit fire) — NOT per agent turn/tool
        call. Entries never seen stay absent (implicitly 1.0); only entries that
        have decayed are tracked, so this walks a small set.
        """
        r = self._cfg.recovery
        for entry_id, s in self._salience.items():
            if entry_id in self._held:
                continue  # a held entry is airtight at 0 — no recovery leak
            if s < 1.0:
                self._salience[entry_id] = min(1.0, s + r)

    # ── inspection (Phase 4 UI read-out; tests) ────────────────────────────

    def current(self, entry_id: str) -> float:
        """Current salience for an entry (1.0 if never decayed)."""
        return self._salience.get(entry_id, 1.0)

    def snapshot(self) -> dict[str, float]:
        """All tracked (decayed-below-1.0) salience values — for inspection."""
        return dict(self._salience)

    def set(self, entry_id: str, salience: float) -> float:
        """
        Manually set an entry's salience (the Phase-4 UI slider / Trap-4 escape).
        Clamped to [0,1]. Marks the entry as already-fired so a set-to-1.0 does
        NOT re-trigger the deterministic first-fire path on the next match — a
        manual override is a deliberate state, not a fresh entry. Returns the
        clamped value actually stored.
        """
        s = max(0.0, min(1.0, salience))
        self._salience[entry_id] = s
        self._fired.add(entry_id)
        return s

    # ── FLATTEN hold (gate→salience coupling) ───────────────────────────────

    def hold(self, entry_id: str) -> None:
        """
        Pin an entry at 0, AIRTIGHT — it cannot ship and cannot recover until
        released. The gate calls this on a gate-memory A when A opens a window, so
        A cannot re-fire and slide the window for the window's life. Idempotent:
        re-holding an already-held entry is a no-op (the window-open turn re-asserts
        the hold harmlessly).

        Does NOT touch the first-fire guard — a held entry that had never fired
        stays un-fired, so on release it gets its honest first-fire. (A is held only
        AFTER it shipped, so in practice it has fired; the guard is irrelevant to
        the hold either way.)
        """
        self._salience[entry_id] = 0.0
        self._held.add(entry_id)

    def release(self, entry_id: str) -> None:
        """
        Lift a flatten hold. The entry stays at 0 but resumes NORMAL recovery on
        the next recover_tick (climbing back toward 1.0 by `recovery`/turn) and can
        ship again. Idempotent — releasing an unheld entry is a no-op.
        """
        self._held.discard(entry_id)

    def is_held(self, entry_id: str) -> bool:
        """Is this entry currently flatten-held at 0? (Gate read-back; tests.)"""
        return entry_id in self._held
