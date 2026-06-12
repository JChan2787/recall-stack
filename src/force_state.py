"""
force_state.py — the manual override ("force") state for Phase 3.5 Half B.

The escape hatch for the salience gate: "the dice are hiding something I want
NOW." The user types a `/force-x` slash command; the hook arms a target here; the
NEXT normal recall consumes it and ships it GATE-BYPASSED and SALIENCE-NEUTRAL.

Why arm-now-fire-next-turn (not fire-immediately): the `/force-x` command turn
itself injects NOTHING (it's a slash command — the skip-guard keeps recall out of
command turns, and a command-turn injection would be a surprise). The forced
content rides in on the user's NEXT normal message, which they were going to send
anyway. So force coexists with the skip-guard instead of fighting it.

Two force kinds:
  - force_mem:   a SEMANTIC query string. On arm, the service embeds it, matches
                 top-N memories, and stores their IDs to force-ship next turn.
  - force_codex: explicit Codex entry IDs (or keywords resolved to IDs). Stored
                 to force-fire next turn.

Forced ships are SALIENCE-NEUTRAL: the gate gets no vote (the user reached past
it), so a forced entry's salience is neither decremented (no habituation) NOR
incremented. The override is invisible to the weight — a deliberate design
decision.

Forced ships BYPASS the `enabled` toggle too (both gates): forcing is an explicit
act of user will, and a disabled entry the user explicitly names should still
come when summoned.

STORAGE: in-memory only (like salience). Armed-now, consumed-next-turn, then
cleared. A restart drops pending force (acceptable — the user just re-issues it).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ForceState:
    """
    Pending force targets, armed by `/force-x`, consumed on the next normal
    recall. Both sets are cleared after one consumption (one-shot delivery).

    mem_ids:   memory IDs to force-ship (already resolved from a force_mem query).
    codex_ids: Codex entry IDs to force-fire.
    """

    mem_ids: set[str] = field(default_factory=set)
    codex_ids: set[str] = field(default_factory=set)

    def arm_mem(self, ids: list[str]) -> None:
        """Arm memory IDs to force-ship next turn (additive — multiple /force-mem
        before a normal turn accumulate rather than overwrite)."""
        self.mem_ids.update(ids)
        logger.info("force armed %d memory id(s); pending mem=%d codex=%d",
                    len(ids), len(self.mem_ids), len(self.codex_ids))

    def arm_codex(self, ids: list[str]) -> None:
        """Arm Codex entry IDs to force-fire next turn (additive)."""
        self.codex_ids.update(ids)
        logger.info("force armed %d codex id(s); pending mem=%d codex=%d",
                    len(ids), len(self.mem_ids), len(self.codex_ids))

    def pending(self) -> bool:
        return bool(self.mem_ids or self.codex_ids)

    def consume(self) -> tuple[set[str], set[str]]:
        """
        Return the armed (mem_ids, codex_ids) and CLEAR them (one-shot delivery).
        Called by the next normal recall. Returns copies; internal sets reset.
        """
        mem, codex = set(self.mem_ids), set(self.codex_ids)
        self.mem_ids.clear()
        self.codex_ids.clear()
        return mem, codex
