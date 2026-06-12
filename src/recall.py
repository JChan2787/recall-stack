"""
recall.py — the core recall algorithm for recall-stack.

Phase 1 (the wedge): embed the user message → semantic recall over ENABLED
scopes → relevance-threshold filter + global trim → format with the PROVENANCE
FRAME.

Phase 2 (memory-anchored Codex): for each surviving prose memory, follow its
`codex_refs` to Codex entries, apply the two gates at fire-time, dedup by entry
ID, and inject the precise payloads in a SEPARATE, accurately-labeled block. The
prose is a fuzzy semantic-search result; the Codex payload is an exact pointer
follow — the injection must not blur those two, so they ride in distinct frames.

The provenance frame is non-negotiable (a core design invariant): the injected
block DECLARES itself as semantic-search results over the current message that
may not be relevant. This keeps the seam visible to the user and stops the
assistant from confabulating relevance onto a near-miss chunk. Filtering and
retrieval must announce themselves, never pass silently as ground truth.

Phase 3 (lexical sweep) and Phase 3.5 (salience decay) layer on later.
"""

from __future__ import annotations

import logging
from typing import Optional

from .codex_engine import evaluate_selective, match_keyword
from .codex_store import CodexEntry, CodexStore
from .gate import DEFAULT_MIN_GAP, GateSpec, GateTracker
from .memory_store import IndexUnavailableError, MemoryStore
from .rerank_client import RerankClient, RerankError
from .salience import SalienceTracker

logger = logging.getLogger(__name__)

# Cosine distance ceiling (lifted from SpindL rag_injector, cosine branch).
_MAX_COSINE_DISTANCE = 1.0


def threshold_to_max_distance(threshold: float) -> float:
    """
    Convert a user-facing relevance threshold to a max cosine distance.

    Dial semantics (as in SpindL): 0.0 = accept everything,
    1.0 = only exact matches. Cosine: max_distance = 1.0 * (1.0 - threshold).
    """
    return _MAX_COSINE_DISTANCE * (1.0 - threshold)


def memory_floor(result: dict) -> Optional[float]:
    """
    A memory's own VALID `relevance_floor`, or None when it has none.

    None covers absent, malformed (non-numeric), and out-of-range — all degrade
    to "no floor" with a warning rather than crashing the recall hot path (the
    `_resolve_gate_spec` belt-and-suspenders; the store-side validation at write
    time is the real guard, this catches a record that slipped through). A stored
    0 can't occur (the store normalizes 0 → cleared), but ≤ 0 degrades the same.
    """
    raw = (result.get("metadata") or {}).get("relevance_floor")
    if raw is None:
        return None
    try:
        f = float(raw)
    except (TypeError, ValueError):
        logger.warning("memory %s has malformed relevance_floor %r; using global",
                       result.get("id"), raw)
        return None
    if not (0 < f <= 1):
        logger.warning("memory %s has out-of-range relevance_floor %r; using global",
                       result.get("id"), raw)
        return None
    return f


def effective_threshold(
    result: dict, global_threshold: Optional[float], floor_enabled: bool
) -> Optional[float]:
    """
    The relevance bar THIS memory is judged against, or None = no filter.

    FLOOR semantics: `max(global, floor)` — a per-memory floor can
    only TIGHTEN a memory's bar, never loosen it, and a raised global auto-lifts
    every floor below it (the floor can never swallow the global slider).
    The floor binds ONLY when the master mode toggle is on (`floor_enabled` — the
    one switch; value-presence is the per-memory opt-in). With the
    master ON and no global filter at all (None), a memory's floor still binds —
    it is that memory's own minimum strictness.
    """
    floor = memory_floor(result) if floor_enabled else None
    if floor is None:
        return global_threshold
    if global_threshold is None:
        return floor
    return max(global_threshold, floor)


def recall(
    store: MemoryStore,
    scopes: list[str],
    message: str,
    top_k: int = 5,
    relevance_threshold: float | None = 0.3,
    floor_enabled: bool = False,
    codex_store: Optional[CodexStore] = None,
    lexical_sweep: bool = False,
    salience: Optional[SalienceTracker] = None,
    forced_mem_ids: Optional[set[str]] = None,
    forced_codex_ids: Optional[set[str]] = None,
    gate: Optional[GateTracker] = None,
    gate_default_window: int = 5,
    rerank_client: Optional["RerankClient"] = None,
    rerank_threshold: float = 0.05,
) -> str:
    """
    Run recall for a user message and return the formatted additionalContext.

    Args:
        store: the MemoryStore.
        scopes: enabled scope names to search.
        message: the user's prompt (the semantic query).
        top_k: max memories to inject (after merge + threshold).
        relevance_threshold: 0.0 (accept all) .. 1.0 (exact only). None = no filter.
        floor_enabled: per-memory floor MASTER toggle. When True, a memory
            carrying a `relevance_floor` in its metadata is judged against
            max(global, floor) in the Stage-2 distance filter — stricter-only; see
            effective_threshold(). False (default) = byte-identical to the
            pipeline without the floor feature. A floor cut is an IRRELEVANCE
            judgment (same family as the global threshold cut and the reranker
            cut) — it NEVER sets suppressed_any, so the suppression-notice truth
            table is undisturbed.
        codex_store: the CodexStore (Phase 2). None → Phase-1 behavior (no Codex).
        lexical_sweep: Phase-3 secondary path. When True, scan the RAW message
            against every enabled Codex entry's keywords and surface hits in a
            separate, cautiously-framed <activated-references> block. Default OFF
            (natural prose drifts; clean-token matches are the exception).
        salience: Phase-3.5 anti-clutter gate. When given, every MATCHED memory /
            Codex entry passes a Bernoulli salience gate before shipping (first
            fire per session is deterministic; re-fires are diced; ship habituates
            down; recovery ticks once per call = once per user message). None →
            no salience (every match ships, the Phase-1..3 behavior).
        forced_mem_ids / forced_codex_ids: Phase-3.5 Half-B force override. Memory
            / Codex IDs the user explicitly forced (via `/force-x` last turn). They
            ship in a dedicated <forced-references> block, BYPASSING the salience
            gate AND the `enabled` toggle, and are SALIENCE-NEUTRAL (the gate gets
            no vote — neither habituated nor recovered by the forced ship). Consumed
            one-shot by the caller; this function just renders them.
        gate: conditional-memory-gate tracker. When given, a memory B
            carrying a gate spec (gate_on / gate_min_gap / gate_window in its
            metadata) ships ONLY if A's window is open this turn — a pure VETO
            layered BEFORE the salience dice (a window-closed B costs no salience).
            Every memory that actually ships is recorded as an activation (which may
            open OTHER memories' windows). The gate's turn clock is ticked here,
            beside the salience recovery tick. None → no gating (all memories
            ungated). FILTER never SUMMON: the gate never injects B.
        gate_default_window: the global window length (turns) a gated memory
            inherits when its metadata omits a per-memory `gate_window`.
        rerank_client: optional reranker. When given, the survivors that
            cleared the vector threshold AND the salience dice are scored 0–1 by a
            cross-encoder reading (query, memory) jointly, and any survivor scoring
            BELOW `rerank_threshold` is DROPPED — a second, finer keep-or-drop gate
            AFTER the coarse vector gate. SALIENCE-FIRST: the reranker scores
            only what the dice kept, never paying to score a resting memory. Purely
            ADDITIVE — None (the default) = no reranking, behavior-identical to
            the unreranked pipeline. STRICTLY DEGRADE-SAFE: any RerankError (server down, hung,
            wrong-server, misaligned) is caught and the survivors ship UNRERANKED
            (the coarse-gated set, just without the fine cut — better than empty,
            because the reranker is additive). The reranker NEVER summons a memory the
            vector gate didn't surface; it can only drop, never add.
        rerank_threshold: the keep-line for the reranker (0–1). A survivor scoring
            below this is dropped. Only consulted when rerank_client is given.

    Returns:
        The additionalContext string (empty if nothing clears the bar).
    """
    if not message.strip() or not scopes:
        return ""

    try:
        results = store.query_scopes(scopes, message, top_k=top_k)
    except IndexUnavailableError as e:
        # The HNSW index never synced to disk and a query hit the un-synced
        # segment. The turn STILL survives on an empty injection,
        # but this failure is NOT routine — it means recall is silently dead until
        # the service restarts, so it gets a LOUD, distinct log (not the generic
        # warning below) and re-raises so the API layer can flip the health flag.
        logger.error(
            "recall index UNAVAILABLE (scope '%s') — HNSW never synced "
            "to disk; recall is returning EMPTY until restart. Raw: %s",
            e.scope, e.original,
        )
        raise
    except Exception as e:
        # Graceful degrade — embed server down, scope error, etc. The original
        # spike proved the turn survives an empty injection.
        logger.warning("recall query failed (memories unavailable): %s", e)
        results = []

    # Distance threshold filter (cosine) + global trim (query_scopes applies
    # top_k per scope, so the merged set can exceed top_k). With the
    # floor mode ON each memory is judged against ITS OWN effective bar —
    # max(global, its relevance_floor) — so a too-loose short memory can't ride
    # a generous global threshold. A floor cut deliberately does NOT set
    # suppressed_any: it's an irrelevance judgment (the same family as this
    # global cut and the reranker cut), not the dice hiding something — the
    # suppression notice is not its concern (the notice truth table holds).
    if results and (relevance_threshold is not None or floor_enabled):
        kept = []
        for r in results:
            eff = effective_threshold(r, relevance_threshold, floor_enabled)
            if eff is None or r["distance"] <= threshold_to_max_distance(eff):
                kept.append(r)
        results = kept
    results = results[:top_k]

    # ── Salience gate on MEMORIES — the pipeline ordering contract ────────
    # Pipeline order (forced by the provenance frame, not chosen):
    #   recall → threshold/trim → SALIENCE-gate memories → pointer-follow ONLY
    #   survivors → keyword sweep → collision dedup → recovery tick.
    # Salience gates memories BEFORE pointer-follow so pointer-follow walks only
    # SHOWN memories: the <linked-references> claim ("the memories above point to
    # this") stays structurally true — a linked payload can NEVER orphan an anchor
    # the dice cut. A pure pointer-follow entry whose anchor is suppressed simply
    # does not ship that turn (no truthful block exists for it). suppressed_any
    # tracks whether the dice hid ANYTHING this turn → drives the suppression notice.
    # ── Gate FLATTEN: release windows that EXPIRED before this turn ────────
    # A gate-memory A is salience-HELD at 0 for its window's life so it cannot
    # re-fire and slide the window (the flatten design, superseding the earlier
    # window-slide design). The
    # hold releases on the FIRST of (B fires | window expires). Expiry is handled
    # HERE, at the top of the turn, BEFORE the veto/salience decisions — so an
    # A whose window just lapsed is back in normal play this very turn. (B-fired
    # release happens below, inside the salience loop, the moment B ships.)
    suppressed_any = False
    if gate is not None and salience is not None:
        for a_uid in gate.expired_holds():
            gate.release_hold(a_uid)
            # DUALITY (see _apply_flatten): the gate keys by uid, salience by
            # content-hash. Resolve A's uid → its content-hash to lift the salience
            # hold on the SAME key salience.gate()/recover_tick() use. A dangling A
            # (deleted) won't resolve — the gate hold is already dropped, so the
            # orphaned salience entry simply recovers normally; harmless.
            loc = store.resolve_uid(a_uid)
            if loc is not None:
                salience.release(loc[1])

    # ── Gate VETO (runs BEFORE salience) ──────────────────────────────────
    # A gated memory B ships only if A's window is open THIS turn. The veto is
    # layered ahead of the salience dice so a window-closed B costs no salience
    # (it was never eligible, so it must not habituate). Ungated memories pass
    # through untouched. A closed gate sets suppressed_any → the suppression
    # notice fires, so a gated-off memory is never an invisible omission. FILTER only:
    # the gate can hide a relevant B, never summon an irrelevant one.
    if gate is not None:
        eligible = []
        for r in results:
            spec = _resolve_gate_spec(r, gate_default_window, store)
            if spec is not None and not gate.is_open(spec):
                suppressed_any = True  # relevant but gate-vetoed this turn
            else:
                eligible.append(r)
        results = eligible

    # The set of uids that ARE gate-targets (some B gates on them) — read once per
    # turn. A shipped memory in this set opens a window → gets flatten-held. (Empty
    # / cheap when no gates exist; the scan is instant at this corpus.)
    gate_targets: set[str] = (
        store.gate_target_uids() if gate is not None else set()
    )

    if salience is not None:
        # DECISION only: roll() is a pure read — the
        # cost (first-fire consumption / habituation) is paid by commit_ship()
        # at the ship line below, AFTER the rerank cut, so a memory the reranker
        # then drops is never charged for an appearance the assistant never saw.
        kept = []
        for r in results:
            if salience.roll(r["id"]):
                kept.append(r)
            else:
                suppressed_any = True
        results = kept

    # ── Rerank pass (the finer keep-or-drop gate) ─────────────────────────
    # SLOT: after the vector threshold + salience dice (so we rerank only what
    # survived both — salience-first: don't pay to score a resting memory),
    # BEFORE pointer-follow (so pointer-follow walks only RERANK-kept memories —
    # the same ordering contract salience holds: a linked payload can never orphan
    # an anchor the reranker cut). The `if results` guard doubles as the cost-guard
    # (no model call on an empty survivor set). DEGRADE-SAFE: any RerankError ships
    # the survivors UNRERANKED (additive feature → coarse-gated set is the floor).
    # A reranker-dropped memory is NOT a salience suppression — it's an irrelevance
    # judgment, so it does NOT set suppressed_any (the suppression notice is about
    # the dice hiding something present, not about the reranker correctly cutting a
    # false neighbor; a reranked-out memory was never a real recall, so announcing it
    # would be noise). The vector gate already let it through as a near-miss; the
    # reranker is saying it shouldn't have.
    if rerank_client is not None and results:
        results = _apply_rerank(rerank_client, message, results, rerank_threshold)

    # ── ship-line bookkeeping — AFTER the last cutting layer ──────────────
    # `results` here IS the shipped
    # set, on every path — rerank off → identical to the old post-salience
    # behavior (no-op reorder); rerank on → only keep-line survivors pay/fire;
    # rerank DEGRADE (RerankError) → _apply_rerank returned the survivors
    # unreranked, and they genuinely ship. Two charges, both meaning "the
    # assistant actually saw it":
    #   - salience.commit_ship: the habituation cost the dice phase
    #     above deliberately did NOT pay — a rerank-cut memory keeps its salience
    #     AND its deterministic first-fire.
    #   - gate bookkeeping: in an earlier revision, the ledger write +
    #     window-open + flatten-hold ran inside the salience block, BEFORE the
    #     rerank cut — so a rerank-cut memory still marked last_fired and opened
    #     its dependents' windows invisibly ("invisible fires"). Each
    #     fire records under the memory's stable mem_uid (NOT its content-hash;
    #     gate_on references the uid so the window survives A's text edits —
    #     the surrogate-identity rule) and may open OTHER B windows. The flatten hold (and
    #     B's early-release of A, _apply_flatten effect 2) is a salience
    #     mechanism, so it still only runs with salience on — a rerank-cut B no
    #     longer releases A's hold, because B never actually shipped. The
    #     salience-off path keeps its no-hold shape (no re-fire dice → no slide).
    for r in results:
        if salience is not None:
            salience.commit_ship(r["id"])
        if gate is not None:
            _record_gate_ship(gate, r)
            if salience is not None:
                _apply_flatten(
                    gate, salience, store, r, gate_targets, gate_default_window
                )

    linked = _follow_codex_refs(results, codex_store) if codex_store else []

    # Phase 3: the lexical sweep (default OFF) is an INDEPENDENT injection source
    # — it reaches Codex entries by a token in the raw message, NOT through any
    # recalled memory. So it must run even when ZERO memories clear the bar (the
    # whole point of the residual-fallback: an anchor-less Codex entry is reachable
    # ONLY by the sweep). The <activated-references> block standing alone with no
    # <memories> is legitimate — its provenance is the message ("matched a token"),
    # not the memories. Coincidental provenance → a more cautious frame.
    activated = (
        _lexical_sweep(message, codex_store) if (codex_store and lexical_sweep) else []
    )

    # Salience gate on Codex entries (they carry their own salience). An entry
    # reached by BOTH paths (collision) must be gated ONCE — gating linked and
    # activated separately would dice the same ID twice (double-habituation + a
    # ship-in-one/suppress-in-other incoherence). So decide per UNIQUE entry ID
    # once, then apply that one decision to both lists.
    if salience is not None:
        codex_ids = {e.id for e in linked} | {e.id for e, _ in activated}
        decisions = {cid: salience.gate(cid) for cid in codex_ids}
        linked = [e for e in linked if decisions[e.id]]
        activated = [(e, kw) for e, kw in activated if decisions[e.id]]
        if any(not v for v in decisions.values()):
            suppressed_any = True

    # Recovery tick — ONCE per recall() == once per user message (the
    # UserPromptSubmit fire). After this turn's gating decisions, so recovery
    # preps the NEXT turn; this turn used this turn's salience.
    if salience is not None:
        salience.recover_tick()

    # Gate turn-clock tick — the SAME event as the salience recovery tick (one
    # per recall() == one per normal user message). Ticked AFTER this turn's
    # gate decisions used the current turn number, so the increment preps the
    # next turn. Same place as recover_tick → the two clocks can never drift.
    # Note: record_ship above stamped A's activation at the
    # pre-increment turn, which is correct — A fired on THIS turn, not the next.
    if gate is not None:
        gate.tick()

    # ── FORCE override (Phase 3.5 Half B) ─────────────────────────────────
    # User-forced memories / Codex entries ship GATE-BYPASSED and SALIENCE-
    # NEUTRAL in their own <forced-references> block. Resolved here (not via the
    # query/sweep), so they're independent of relevance, the enabled toggle, AND
    # the salience dice — the user reached past every gate, so no gate votes.
    # Salience-neutral = we do NOT call salience.gate() on them (no habituation)
    # and the recovery tick already ran above without touching them either.
    forced_mems = _resolve_forced_mems(store, scopes, forced_mem_ids)
    forced_codex = _resolve_forced_codex(codex_store, forced_codex_ids)

    # Dedup: a forced entry that ALSO surfaced via the normal path is shown ONLY
    # in the forced block (the stronger, user-intended provenance) — drop it from
    # the normal results/linked/activated so it isn't double-injected.
    if forced_mems:
        fm_ids = {m["id"] for m in forced_mems}
        results = [r for r in results if r["id"] not in fm_ids]
    if forced_codex:
        fc_ids = {e.id for e in forced_codex}
        linked = [e for e in linked if e.id not in fc_ids]
        activated = [(e, kw) for e, kw in activated if e.id not in fc_ids]

    # Nothing cleared any path → empty injection (turn proceeds memory-blind), so
    # ship NOTHING — no block, no end-marker, no suppression notice.
    # This RETIRES the earlier exception that kept a lone notice when the dice
    # suppressed everything ("the dice hid everything and said nothing"): with the
    # downstream filtering tools now in place, narrating empty space is a token waste,
    # and a suppressed memory is almost always already in this session's context (it
    # was rested precisely BECAUSE it shipped recently). `suppressed_any` no longer
    # forces a block — the notice only rides a NON-EMPTY <memories> list (see
    # _format). Codex still ships independently: a forced/swept Codex entry with zero
    # memories produces a real block (its own provenance frame), just no memory
    # suppression notice.
    if (
        not results and not linked and not activated
        and not forced_mems and not forced_codex
    ):
        return ""

    return _format(
        results,
        linked,
        activated,
        suppressed_any=suppressed_any,
        forced_mems=forced_mems,
        forced_codex=forced_codex,
    )


def _record_gate_ship(gate: GateTracker, result: dict) -> None:
    """
    Record a shipped memory's activation under its STABLE mem_uid.

    The gate keys by uid on BOTH sides — record here under uid, look up windows
    (gate_on) under uid — so a window survives an edit to A's text (which re-keys
    its content-hash but never its uid). A memory with no uid (a legacy
    record that slipped the uid migration) simply isn't recorded: it can't be a
    gate-memory anyway, since gate_on references uids. Belt-and-suspenders, never
    a crash on the recall hot path.
    """
    uid = (result.get("metadata") or {}).get("mem_uid")
    if uid:
        gate.record_ship(uid)


def _apply_flatten(
    gate: GateTracker,
    salience: SalienceTracker,
    store: MemoryStore,
    result: dict,
    gate_targets: set[str],
    default_window: int,
) -> None:
    """
    The FLATTEN coupling: when a memory ships, drive the gate↔salience hold.

    THE KEY DUALITY (read this before touching it): salience keys by CONTENT-HASH
    (`result["id"]` — the same key the salience roll/commit pair uses), while
    the gate keys by stable UID (`mem_uid` / `gate_on`). So every salience.hold /
    salience.release here takes a CONTENT-HASH, and every gate.open_hold /
    release_hold takes a UID. Mixing them silently breaks the hold (the held key
    would never match the gated key). Hence the explicit uid↔hash resolution.

    Two independent effects for the just-shipped memory `r` (a chain memory can be
    BOTH — handle each on its own):

    1. `r` is a gate-TARGET A (its uid opens some B's window): HOLD A airtight at
       salience 0 until its window ends — A cannot re-fire and slide. Window end =
       current_turn + the widest dependent-B window. salience.hold uses A's OWN
       content-hash (`r["id"]`); gate.open_hold uses A's uid.
    2. `r` is a gated B (it carries gate_on): B just fired inside the window → the
       window did its job → RELEASE A's hold EARLY. We have A's uid (B.gate_on) and
       must resolve it to A's content-hash for salience.release.
    """
    meta = result.get("metadata") or {}
    self_uid = meta.get("mem_uid")
    self_hash = result["id"]

    # (1) This shipped memory is a gate-target A → open + hold its window.
    if self_uid and self_uid in gate_targets:
        window = store.max_window_for_target(self_uid, default_window)
        gate.open_hold(self_uid, gate.now() + window)
        salience.hold(self_hash)  # airtight at 0 on A's OWN salience key (hash)

    # (2) This shipped memory is a gated B → release its gate-A early.
    b_gate_on = meta.get("gate_on")
    if isinstance(b_gate_on, str) and b_gate_on and gate.is_holding(b_gate_on):
        gate.release_hold(b_gate_on)
        loc = store.resolve_uid(b_gate_on)  # uid → (scope, content_hash) for salience
        if loc is not None:
            salience.release(loc[1])  # release A on its content-hash key


def _apply_rerank(
    rerank_client: RerankClient,
    message: str,
    results: list[dict],
    threshold: float,
) -> list[dict]:
    """
    Score the survivors against the message and DROP those below the
    keep-line. Returns the kept subset, preserving the input order (which is
    relevance-sorted from the vector query — the reranker filters, it does NOT
    re-sort here; the survivors stay in their vector-distance order).

    DEGRADE-SAFE: a RerankError (server down/hung/wrong/
    misaligned) means the reranker said nothing usable, so we return the survivors
    UNTOUCHED (ship unreranked) — the reranker is purely additive, so its absence
    is the coarse-gated floor, never an empty turn. Logged at WARNING (not silent)
    so an always-degrading reranker is visible, but never a hot-path crash.

    The score list aligns 1:1 with `results` by position (RerankClient.rerank
    re-aligns by the response `index` and refuses a misaligned set), so a simple
    zip is correct: documents go out in results-order, scores come back in
    results-order.
    """
    documents = [r["content"] for r in results]
    try:
        scores = rerank_client.rerank(message, documents)
    except RerankError as e:
        logger.warning(
            "rerank failed (%s) — shipping %d survivor(s) UNRERANKED (degrade)",
            e, len(results),
        )
        return results

    kept = [r for r, s in zip(results, scores) if s >= threshold]
    if len(kept) != len(results):
        logger.debug(
            "rerank kept %d/%d survivor(s) at threshold %.3f",
            len(kept), len(results), threshold,
        )
    return kept


def _resolve_gate_spec(
    result: dict, default_window: int, store: Optional[MemoryStore] = None
) -> Optional[GateSpec]:
    """
    Build a GateSpec from a memory's metadata, coalescing the per-memory override
    against the global default. Returns None for an ungated memory (no
    `gate_on`) — the common case, which the caller treats as "always eligible".

    Resolution (the one place the rule lives):
      gate_on:  required; the stable mem_uid of gate-memory A (NOT a content-hash
                — the uid is what survives A's edits). Absence means ungated → None.
      min_gap:  ALWAYS DEFAULT_MIN_GAP (1) — the lead-in is FIXED, not per-memory.
                The window is [X+1, X+Y]: B eligible the turn after A fires,
                same-turn-as-A always forbidden. (Deliberately one knob only — Y.
                The lead-in is not a dial; any stored `gate_min_gap` is ignored.)
      window:   per-memory `gate_window` if present, else the global default Y —
                the ONLY per-memory tunable.

    DANGLING-GATE SELF-HEAL: if `gate_on` no longer resolves to a live
    memory — A was DELETED — the gate has lost its referent, so B reverts to a
    NORMAL ungated memory (returns None → always eligible, ships on its own
    relevance). This is the chosen ON-DELETE behavior, repaired at RECALL so
    it's automatic the instant A is gone (even mid-session) without mutating B's
    stored metadata. The inert `gate_on` lingers harmlessly until B's drawer is
    next edited. Without a `store` to check against, the dangling test is skipped
    (the field is trusted) — but the live path always passes one.

    Malformed values (non-int window, present-but-empty gate_on) degrade to ungated
    rather than raising — a recall turn must never crash on a bad metadata field
    (the store-side validation at add()-time is the real guard; this is belt-and-
    suspenders for a record that slipped through).
    """
    meta = result.get("metadata") or {}
    gate_on = meta.get("gate_on")
    if not gate_on or not isinstance(gate_on, str):
        return None
    # Dangling gate → treat B as ungated (A was deleted). Self-heal, no write.
    if store is not None and not store.uid_exists(gate_on):
        logger.debug(
            "memory %s gates on a deleted memory (uid %s) — treating as ungated",
            result.get("id"), gate_on,
        )
        return None
    try:
        window = int(meta["gate_window"]) if meta.get("gate_window") is not None else default_window
    except (TypeError, ValueError):
        logger.warning("memory %s has malformed gate_window; treating as ungated",
                       result.get("id"))
        return None
    # min_gap is FIXED at 1 — never read from metadata (deliberately not a dial).
    return GateSpec(gate_on=gate_on, min_gap=DEFAULT_MIN_GAP, window=window)


def _follow_codex_refs(
    results: list[dict], codex_store: CodexStore
) -> list[CodexEntry]:
    """
    Memory-anchored Codex pointer-follow (Phase 2).

    For each surviving prose memory, read its `codex_refs` (already decoded to a
    list by MemoryStore.query) and resolve each ID through BOTH gates
    (CodexStore.get_enabled_entry returns None unless the entry AND its index are
    enabled — enforced at fire-time, a landmine learned from SpindL). Gate 1 (the chunk
    references this entry) is the ref itself.

    Dedup by entry ID (Option A): an entry reachable via multiple memories fires
    AT MOST ONCE. NO volume cap (Option B rejected) — a vague query that pulls
    many anchors must not be silently truncated; over-injecting beats dropping
    the wanted pointer. First-seen order is preserved (memories are already
    relevance-sorted, so the most-relevant anchor's pointer leads).
    """
    seen: set[str] = set()
    entries: list[CodexEntry] = []
    for r in results:
        refs = (r.get("metadata") or {}).get("codex_refs") or []
        if not isinstance(refs, list):
            continue
        for ref in refs:
            if ref in seen:
                continue  # dedup by entry ID (Option A)
            seen.add(ref)
            entry = codex_store.get_enabled_entry(ref)  # Gate 2a + 2b at fire-time
            if entry is not None:
                entries.append(entry)
    return entries


def _lexical_sweep(
    message: str, codex_store: CodexStore
) -> list[tuple[CodexEntry, str]]:
    """
    Phase-3 lexical sweep (the secondary "weak bonus" path, default OFF).

    Scan the RAW user message against every enabled Codex entry's `keywords`
    (the SpindL-lifted `match_keyword`: regex / whole-word / substring). An entry
    fires on its FIRST matching keyword; that keyword becomes the entry's
    provenance handle (the activated block leads with the matched keyword, NOT the
    ID — the token in the message is the accurate "why this showed up").

    Both gates still apply at fire-time (`get_enabled_entry`): a disabled entry or
    index never fires, sweep or not. Dedup by entry ID is the caller's job (an
    entry can't appear twice here — one fire per entry on first-keyword-hit — but
    it MAY collide with a pointer-follow hit; the format layer resolves that).

    Returns (entry, matched_keyword) pairs in entry-store order.
    """
    hits: list[tuple[CodexEntry, str]] = []
    for entry in codex_store.all_entries():
        if not entry.keywords:
            continue
        matched = next((k for k in entry.keywords if match_keyword(message, k)), None)
        if matched is None:
            continue
        # Selective (AND/NOT) gate: a primary hit on a `selective` entry
        # only fires if its secondary keys satisfy `selective_logic`. Non-selective
        # entries pass straight through (evaluate_selective is a no-op for them), so
        # this is behavior-preserving for every entry that doesn't opt in. The
        # matched PRIMARY keyword stays the provenance handle — secondaries gate,
        # they don't relabel.
        if not evaluate_selective(message, entry, primary_matched=True):
            continue
        # Re-resolve through the gates — all_entries() ignores them by design.
        gated = codex_store.get_enabled_entry(entry.id)
        if gated is not None:
            hits.append((gated, matched))
    return hits


def _resolve_forced_mems(
    store: MemoryStore, scopes: list[str], forced_mem_ids: Optional[set[str]]
) -> list[dict]:
    """
    Fetch user-forced memories by ID, gate-bypassed (ignores relevance AND the
    enabled toggle). Graceful-degrade: any store error → no forced mems (a broken
    force must never break the turn). Returns query()-shaped dicts.
    """
    if not forced_mem_ids:
        return []
    try:
        return store.get_by_ids(scopes, list(forced_mem_ids))
    except Exception as e:
        logger.warning("forced-mem resolve failed: %s", e)
        return []


def _resolve_forced_codex(
    codex_store: Optional[CodexStore], forced_codex_ids: Optional[set[str]]
) -> list[CodexEntry]:
    """
    Fetch user-forced Codex entries by ID, gate-bypassed (uses raw `get()`, NOT
    `get_enabled_entry` — forcing overrides both enable gates). Missing IDs are
    skipped. Graceful-degrade on any error.
    """
    if not forced_codex_ids or codex_store is None:
        return []
    out: list[CodexEntry] = []
    for cid in forced_codex_ids:
        try:
            entry = codex_store.get(cid)  # raw fetch — bypasses gates
        except Exception as e:
            logger.warning("forced-codex resolve failed for %s: %s", cid, e)
            entry = None
        if entry is not None:
            out.append(entry)
    return out


def _format(
    results: list[dict],
    linked: Optional[list[CodexEntry]] = None,
    activated: Optional[list[tuple[CodexEntry, str]]] = None,
    suppressed_any: bool = False,
    forced_mems: Optional[list[dict]] = None,
    forced_codex: Optional[list[CodexEntry]] = None,
) -> str:
    """
    Format retrieved memories (+ any linked Codex payloads) into the
    additionalContext block with the provenance frame. Shape follows the agreed
    injection spec: one header frame, the N qualified
    entries comma-separated (no trailing comma on the last), one footer frame.

    `suppressed_any` (Phase 3.5): True when the salience gate hid at least one
    matched memory/entry THIS turn. When True, a single SUPPRESSION NOTICE leads
    the block, declaring the view is SAMPLED (a dice-hidden memory must not
    be a silent omission). The line is CONDITIONAL — it appears ONLY on
    turns where something was actually suppressed, never as per-turn boilerplate
    (a disclaimer that fires every turn is itself clutter, the
    very thing salience fights). No suppression → no line.

    Each memory is prefixed with its EVENT-date (`occurred` metadata) when known,
    or `[date unknown]` when not — never the write-date (which would misrepresent
    a stored-in-June memory of a February event). Announce unknowns explicitly
    rather than showing a silent or wrong date.

    The THREE-BLOCK layout, each block labeled by its true provenance:
      - <memories>             fuzzy vector search (may be irrelevant).
      - <linked-references>    Codex reached by pointer-follow from a recalled
                               memory — curated, deterministic. Shows the entry ID
                               (it was reached BY id, so id is the accurate handle).
      - <activated-references> Codex reached by the lexical keyword sweep on the
                               raw message — coincidental. Leads with the MATCHED
                               KEYWORD (reached by a token, so the token is the
                               accurate handle). Cautious frame. (Phase 3, default OFF.)

    Collision (entry reached by BOTH paths in one turn): dedup by ID (Option A);
    content materialized ONCE in <linked-references> (the stronger, curated side),
    a see-also STUB by ID in <activated-references>. Both provenances stay visible;
    no duplicated payload. The ordering contract (pointer-follow walks only shown
    memories) guarantees a linked entry is legitimately anchored, so linked wins
    the content; the stub never dangles.

    Memory date prefix: EVENT-date (`occurred`) when known, else `[date unknown]`
    — never the write-date (a stored-in-June memory of a February event must not
    read [2026-06]). Announce unknowns explicitly rather than showing a wrong
    date.
    """
    linked = linked or []
    activated = activated or []
    forced_mems = forced_mems or []
    forced_codex = forced_codex or []
    linked_ids = {e.id for e in linked}

    block = ""
    # Conditional suppression notice (Phase 3.5) — gated on `results` (the vector
    # <memories> block), NOT mere suppression. The note is
    # ABOUT suppressed memories — "this memory list is partial" — so it only earns
    # its tokens when there IS a <memories> list to be partial OF. Two cases it now
    # correctly stays SILENT on (was a bug: a note floating above no memories):
    #   - salience/gate suppressed memories AND nothing survived to ship (rerank cut
    #     every survivor, or every hit failed the threshold) → no <memories> → no note.
    #   - ONLY Codex shipped (a forced Codex entry, or the lexical sweep) with zero
    #     vector memories → the Codex blocks carry their OWN provenance frames ("exact
    #     entries" / "matched a token, may be incidental"); the memory suppression
    #     notice is not a Codex concern, so it does not fire. (The original
    #     "ship the note alone above an empty block" contract is retired — with
    #     additional filtering tools downstream, narrating empty space is a token
    #     waste, and the per-block provenance frames already carry the disclosure load.)
    if suppressed_any and results:
        block += (
            "[Note: this is a sampled view — some recently- or repeatedly-shown "
            "memories may be resting this turn and are not listed below. Ask "
            "directly if you need something you expected to see.]\n"
        )
    # FORCED block leads the content (Phase 3.5 Half B) — the user explicitly
    # summoned these last turn, gate- and salience-bypassed. Highest-priority
    # provenance: "you forced this", so it sits above the search/pointer results.
    if forced_mems or forced_codex:
        block += _format_forced(forced_mems, forced_codex)
    # The <memories> block renders ONLY when memories cleared the bar. An empty
    # <memories></memories> would assert "here are search results" when there are
    # none — a false claim. When only the sweep fired (anchor-less keyword hit, no
    # recalled prose), the activated block stands alone, labeled by its message
    # provenance. (Linked can't exist without memories — pointer-follow needs
    # survivors — so its "the memories above" label is always backed.)
    if results:
        entries = [f"{_date_tag(r)} {r['content']}" for r in results]
        body = ",\n".join(entries)  # comma BETWEEN entries; last has none
        block += (
            "[Retrieved memories — results of a semantic search over the message "
            "below, from past sessions. They may not be relevant; weigh them only "
            "if they are.]\n"
            "<memories>\n"
            f"{body}\n"
            "</memories>\n"
        )
    if linked:
        block += _format_linked(linked)
    if activated:
        block += _format_activated(activated, linked_ids)
    block += "[End of retrieved context. Respond to the user's message above.]"
    return block


def _format_forced(
    forced_mems: list[dict], forced_codex: list[CodexEntry]
) -> str:
    """
    The <forced-references> block (Phase 3.5 Half B) — content the user explicitly
    SUMMONED via `/force-x` last turn, shipped gate-bypassed and salience-neutral.
    Explicit provenance: "you forced this" — NOT a search result, NOT a pointer-
    follow, NOT a keyword hit. The user reached past every automatic gate, so the
    frame says exactly that. Forced memories carry their event-date tag (same as
    <memories>); forced Codex entries lead with their `(id: …)` handle.
    """
    parts: list[str] = []
    for m in forced_mems:
        parts.append(f"{_date_tag(m)} {m['content']}")
    for e in forced_codex:
        parts.append(f"(id: {e.id})\n{e.content}")
    body = "\n\n".join(parts)
    return (
        "[Forced references — you explicitly summoned these last turn (a /force "
        "override). Shown regardless of relevance, toggles, or salience.]\n"
        "<forced-references>\n"
        f"{body}\n"
        "</forced-references>\n"
    )


def _format_linked(linked: list[CodexEntry]) -> str:
    """
    The <linked-references> block — Codex reached by pointer-follow. Explicitly
    labeled as EXACT payloads the memories above point to, NOT search results.
    Each payload leads with its `(id: …)` handle (reached BY id — the accurate
    provenance). Entries separated by a blank line.
    """
    payloads = "\n\n".join(f"(id: {e.id})\n{e.content}" for e in linked)
    return (
        "[Linked references — exact entries the memories above point to. These "
        "are precise stored payloads (code, identifiers, file pointers), not "
        "search results.]\n"
        "<linked-references>\n"
        f"{payloads}\n"
        "</linked-references>\n"
    )


def _format_activated(
    activated: list[tuple[CodexEntry, str]], linked_ids: set[str]
) -> str:
    """
    The <activated-references> block — Codex reached by the lexical keyword sweep
    (Phase 3, coincidental provenance). Each entry leads with its MATCHED KEYWORD
    (the accurate handle: a token in the message triggered it), NOT the ID.

    Collision handling: an entry ALSO reached by pointer-follow (its ID is in
    `linked_ids`) has its content materialized in <linked-references> already, so
    here it gets only a see-also STUB by ID — both provenances visible, payload
    once. The entry ID reappears in this block ONLY on a stub, to cross-reference
    back into the linked block.
    """
    parts: list[str] = []
    for entry, keyword in activated:
        if entry.id in linked_ids:
            parts.append(
                f'(also matched keyword: "{keyword}" → see {entry.id} under '
                "Linked references)"
            )
        else:
            parts.append(f'(matched keyword: "{keyword}")\n{entry.content}')
    body = "\n\n".join(parts)
    return (
        "[Keyword-activated references — matched a token in your message; may be "
        "incidental.]\n"
        "<activated-references>\n"
        f"{body}\n"
        "</activated-references>\n"
    )


def _date_tag(result: dict) -> str:
    """`[<event-date>]` when known, else `[date unknown]`. Never the write-date."""
    occurred = (result.get("metadata") or {}).get("occurred")
    return f"[{occurred}]" if occurred else "[date unknown]"
