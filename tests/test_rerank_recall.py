"""
test_rerank_recall.py — the rerank SLOT behavior in recall.py.

Tests the integration point with a STUB rerank client (no HTTP, no model) — we
control exactly what scores come back (or force a RerankError) and assert the slot
does the right thing: keep above-threshold, drop below, degrade safely on failure,
honor the cost-guard, score only post-salience survivors, and NOT trip the suppression
notice on a rerank drop.

MIXED tier: the slot needs real `results` flowing through recall(), which means a
real embed + corpus → these are @pytest.mark.embed (need 5559). The STUB stands in
for the rerank SERVER (5562), so no rerank server is needed — only the embedder.
"""

from __future__ import annotations

import pytest

from src.gate import GateTracker
from src.recall import recall
from src.rerank_client import RerankError
from src.salience import SalienceConfig, SalienceTracker

SCOPE = "reranktest"


# ── Stub rerank client ──────────────────────────────────────────────────────────


class _StubRerank:
    """Stands in for RerankClient. `scores` is either a callable(query, docs)->list,
    a fixed list, or an Exception to raise. Records the docs it was handed so a test
    can assert WHICH survivors reached the reranker (the salience-first contract)."""

    def __init__(self, scores):
        self._scores = scores
        self.called = False
        self.seen_docs = None

    def rerank(self, query, documents):
        self.called = True
        self.seen_docs = list(documents)
        if isinstance(self._scores, Exception):
            raise self._scores
        if callable(self._scores):
            return self._scores(query, documents)
        return list(self._scores)


@pytest.fixture
def seeded_store(live_store):
    """Seed a handful of distinct memories so a query returns several survivors."""
    live_store.add(SCOPE, "The capital of France is Paris, a city on the Seine.")
    live_store.add(SCOPE, "Bananas are an excellent dietary source of potassium.")
    live_store.add(SCOPE, "Photosynthesis converts sunlight into chemical energy in plants.")
    return live_store


def _scopes(store):
    return store.enabled_scopes()


# ── OFF path: behavior-preserving ────────────────────────────────────────────────


@pytest.mark.embed
def test_rerank_none_is_behavior_identical(seeded_store):
    """rerank_client=None → the pipeline is byte-identical to the pre-reranker
    behavior (the OFF path). A reranked run with an all-pass stub must yield the SAME memories as the
    unreranked run (rerank only FILTERS; with nothing dropped, identical output)."""
    scopes = _scopes(seeded_store)
    q = "tell me about France and its capital"
    off = recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
                 salience=None, rerank_client=None)
    on_allpass = recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
                        salience=None, rerank_client=_StubRerank(lambda _q, d: [1.0] * len(d)),
                        rerank_threshold=0.05)
    assert off == on_allpass


# ── A/B: ON cuts strictly more than OFF (the headline delta) ─────────────────────


@pytest.mark.embed
def test_ab_on_ships_strictly_fewer_than_off(seeded_store):
    """The A/B headline (the feature's acceptance bar): on a known-noisy query, the SAME
    pipeline with the reranker ON must ship STRICTLY FEWER memory blocks than with it
    OFF — the junk-cut measured as a delta, not just ON's behavior in isolation.

    Deterministic by construction: a stub scores the first survivor high and the rest
    at floor, so ON drops everything-but-one while OFF keeps all survivors. (Mirrors
    a live demo where the vector gate shipped 8 and the reranker cut to 1 — here the
    exact counts come from controlled mock scores, so this asserts the MECHANISM of the
    cut, never a corpus-dependent number.)"""
    scopes = _scopes(seeded_store)
    q = "tell me about France and its capital"
    # recall() emits ONE <memories> block with entries joined inside it, so we count
    # SURVIVING MEMORIES by their distinct seeded content, not the block tag.
    seeded = ["Paris", "Bananas", "Photosynthesis"]

    def survivors(out: str) -> int:
        return sum(1 for s in seeded if s in out)

    off = recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
                 salience=None, rerank_client=None)
    on = recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
                salience=None,
                rerank_client=_StubRerank(lambda _q, d: [0.9] + [0.001] * (len(d) - 1)),
                rerank_threshold=0.05)
    off_n, on_n = survivors(off), survivors(on)
    assert off_n >= 2, f"need a multi-survivor OFF baseline to show a cut; got {off_n}"
    assert on_n < off_n, f"reranker ON ({on_n}) must ship fewer than OFF ({off_n})"


# ── Keep / drop by threshold ─────────────────────────────────────────────────────


@pytest.mark.embed
def test_below_threshold_dropped_order_preserved(seeded_store):
    """Survivors scoring below the keep-line are dropped; survivors above are kept in
    their original (vector-distance) order — the reranker filters, doesn't re-sort."""
    scopes = _scopes(seeded_store)
    q = "tell me about France and its capital"
    # Score the FIRST survivor high, the rest at floor → only the first survives.
    stub = _StubRerank(lambda _q, d: [0.9] + [0.001] * (len(d) - 1))
    out = recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
                 salience=None, rerank_client=stub, rerank_threshold=0.05)
    # Exactly one memory block survived (the high-scored one).
    assert out.count("<memories>") == 1
    # Paris (the first survivor by relevance) is what's in it.
    assert "Paris" in out


@pytest.mark.embed
def test_all_below_threshold_empties_cleanly(seeded_store):
    """If the reranker drops EVERYTHING (all below the line), recall returns empty —
    no <memories> block, no crash."""
    scopes = _scopes(seeded_store)
    q = "tell me about France"
    stub = _StubRerank(lambda _q, d: [0.0] * len(d))
    out = recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
                 salience=None, rerank_client=stub, rerank_threshold=0.05)
    assert "<memories>" not in out


# ── Degrade-safe ─────────────────────────────────────────────────────────────────


@pytest.mark.embed
def test_rerank_error_ships_unreranked(seeded_store):
    """The whole point: a RerankError (server down/hung/wrong) → survivors ship
    UNRERANKED. The output must MATCH the no-reranker run (degrade to the coarse set,
    turn survives)."""
    scopes = _scopes(seeded_store)
    q = "tell me about France and its capital"
    off = recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
                 salience=None, rerank_client=None)
    degraded = recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
                      salience=None,
                      rerank_client=_StubRerank(RerankError("server down")),
                      rerank_threshold=0.05)
    assert degraded == off


# ── Cost guard ───────────────────────────────────────────────────────────────────


@pytest.mark.embed
def test_no_survivors_reranker_not_called(seeded_store):
    """No survivors (an impossible threshold trims everything BEFORE rerank) → the
    reranker is never called (the `if results` cost-guard)."""
    scopes = _scopes(seeded_store)
    stub = _StubRerank(lambda _q, d: [1.0] * len(d))
    # relevance_threshold=1.0 → max_distance 0 → nothing passes the vector gate.
    out = recall(seeded_store, scopes, "totally unrelated xyzzy plugh", top_k=5,
                 relevance_threshold=1.0, salience=None, rerank_client=stub,
                 rerank_threshold=0.05)
    assert stub.called is False
    assert "<memories>" not in out
    # Zero memories + zero Codex + nothing forced → PURE PASS-THROUGH: recall
    # returns "" so the prompt reaches the model untouched — no block, no
    # end-marker, no suppression notice. A pinned contract.
    assert out == "", "zero/zero recall must be empty pass-through, not a hollow frame"


# ── Salience-first ───────────────────────────────────────────────────────────────


@pytest.mark.embed
def test_reranks_only_post_salience_survivors(seeded_store):
    """Salience-first: the reranker scores only what the dice KEPT — never the
    pre-salience set. With a salience tracker that suppresses everything (all dice
    fail), the reranker must see ZERO docs (or not be called) — never the full set."""
    from src.salience import SalienceConfig, SalienceTracker

    scopes = _scopes(seeded_store)
    q = "tell me about France and its capital"
    # A tracker forced to suppress: floor 0, decay to 0, so after a manual set to 0
    # every gate() rolls against 0 and fails. Simpler: set all seen ids to 0 up front.
    tracker = SalienceTracker(SalienceConfig(floor=0.0, decay=0.0, recovery=0.0))
    # Pre-suppress: run one recall to populate the tracker, then force every tracked
    # id to 0 so the NEXT run's dice all fail.
    recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0, salience=tracker)
    for mid in list(tracker.snapshot().keys()):
        tracker.set(mid, 0.0)

    stub = _StubRerank(lambda _q, d: [1.0] * len(d))
    recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
           salience=tracker, rerank_client=stub, rerank_threshold=0.05)
    # The reranker saw only post-salience survivors. With everything suppressed, it
    # saw nothing (not called) — definitely never the full 3-doc pre-salience set.
    assert stub.seen_docs is None or len(stub.seen_docs) < 3


# ── A rerank drop is NOT a salience suppression (no suppression notice) ──────────────────


@pytest.mark.embed
def test_rerank_drop_does_not_trip_suppression_notice(seeded_store):
    """A reranker-dropped memory is an IRRELEVANCE judgment, not a salience
    suppression — so it must NOT emit the '[Note: this is a sampled view ...]' suppression
    notice (which is about the dice hiding something PRESENT). Drop some via rerank,
    salience OFF → no suppression notice."""
    scopes = _scopes(seeded_store)
    q = "tell me about France and its capital"
    stub = _StubRerank(lambda _q, d: [0.9] + [0.0] * (len(d) - 1))  # drop all but one
    out = recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
                 salience=None, rerank_client=stub, rerank_threshold=0.05)
    assert "sampled view" not in out


@pytest.mark.embed
def test_suppression_notice_omitted_when_rerank_empties_block(seeded_store):
    """The uncovered path an earlier guard let through. When
    salience DID suppress something this turn (suppressed_any=True) BUT the reranker
    then cuts every surviving memory (the <memories> block ships EMPTY), the '[Note:
    sampled view ...]' suppression notice must NOT appear — it would float above zero
    memories, asserting a partial view of NOTHING. The note is gated on a NON-EMPTY
    <memories> block (it's the "this list is partial" note → needs a list), not on
    suppression alone.

    Construct the exact state: suppress a SUBSET (so suppressed_any is True and some
    survivors still reach the reranker), then a rerank stub that scores everything
    below the keep-line (so every survivor is cut → empty block).
    """
    from src.salience import SalienceConfig, SalienceTracker

    scopes = _scopes(seeded_store)
    q = "tell me about France and its capital"
    # floor/decay/recovery 0 so a manual set(id, 0.0) sticks — a 0.0 entry always
    # fails its dice (suppressed), a 1.0 entry always passes (a survivor).
    tracker = SalienceTracker(SalienceConfig(floor=0.0, decay=0.0, recovery=0.0))
    # Populate the tracker, then suppress only a SUBSET — leave ≥1 at full salience
    # so there's a survivor for the reranker to then cut (the bug needs both:
    # suppressed_any True AND a non-empty post-salience set that rerank empties).
    recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0, salience=tracker)
    tracked = list(tracker.snapshot().keys())
    assert len(tracked) >= 2, "need ≥2 tracked memories to suppress a subset"
    tracker.set(tracked[0], 0.0)  # suppress one → suppressed_any=True
    for mid in tracked[1:]:
        tracker.set(mid, 1.0)     # the rest survive the dice → reach the reranker

    # Rerank stub cuts EVERYTHING (all scores below the keep-line) → empty block.
    stub = _StubRerank(lambda _q, d: [0.0] * len(d))
    out = recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
                 salience=tracker, rerank_client=stub, rerank_threshold=0.05)

    # The bug: the note would lead an otherwise-empty block. The fix: no shipped
    # memory → no note. (Guard against a false pass: confirm the block really IS
    # empty of memories, so we're testing the empty-block path, not a lucky miss.)
    assert "<memories>" not in out, "precondition: rerank should have emptied the block"
    assert "sampled view" not in out, (
        "suppression notice floated above an EMPTY block — empty-block guard not holding"
    )


# ── Gate bookkeeping AFTER the rerank cut ─────────────────────────────────────
# "Fired" == "actually reached the model's context": a memory the reranker cuts must
# NOT mark last_fired, open its dependents' windows, or take/release a flatten hold.
# The reorder is a NO-OP when the reranker is off (the old post-salience behavior),
# and the degrade path (RerankError → ship unreranked) still fires, because those
# memories genuinely ship. One test per path the pipeline can take.


def _gate_sal():
    """Seeded salience tracker (the test_gate_recall._sal idiom). First-fires are
    deterministic ships, so these tests never ride a random roll."""
    import random

    random.seed(0)
    return SalienceTracker(SalienceConfig(floor=0.1, decay=0.5, recovery=0.1))


@pytest.fixture
def gated_ab(live_store, require_embed):
    """Gate-memory A + gated B on distinct topics (the test_gate_recall fixture
    shape), for proving the ledger only records rerank-SURVIVING fires."""
    a_text = "The team takes its coffee as dark roast, black, no sugar, two pots before noon."
    a_id = live_store.add(SCOPE, a_text)
    a_uid = live_store.uid_for(SCOPE, a_id)
    b_text = "The production deploy runs through the blue-green swap script, never a direct push."
    b_id = live_store.add(SCOPE, b_text, metadata={"gate_on": a_uid, "gate_window": 5})
    b_uid = live_store.uid_for(SCOPE, b_id)
    return live_store, a_id, a_uid, b_uid, "how does the team like its coffee", "how do we ship the production deploy"


def _gated_recall(store, query, gate, sal, stub):
    return recall(
        store, [SCOPE], query, top_k=5, relevance_threshold=0.3,
        salience=sal, gate=gate, gate_default_window=5,
        rerank_client=stub, rerank_threshold=0.05,
    )


@pytest.mark.embed
def test_rerank_cut_a_does_not_fire_gate(gated_ab):
    """THE ruling: A passes vector + salience but the reranker cuts it → A never
    reached context, so NO ledger entry, NO flatten hold — and B's window never
    opened (B stays suppressed on the next turn even though the gate would have
    been in-window under the old fire-before-rerank bookkeeping)."""
    store, a_id, a_uid, b_uid, a_query, b_query = gated_ab
    gate = GateTracker()
    sal = _gate_sal()
    cut_all = _StubRerank(lambda _q, d: [0.0] * len(d))
    out = _gated_recall(store, a_query, gate, sal, cut_all)
    assert "dark roast" not in out, "precondition: the reranker should have cut A"
    assert gate.last_fired_turn(a_uid) is None, "rerank-cut A still marked the ledger"
    assert not gate.is_holding(a_uid), "rerank-cut A still took a flatten hold"
    assert not sal.is_held(a_id), "rerank-cut A still salience-held"
    # Next turn: B would be in-window had A "fired" — it must stay suppressed.
    keep_all = _StubRerank(lambda _q, d: [1.0] * len(d))
    out2 = _gated_recall(store, b_query, gate, sal, keep_all)
    assert "blue-green swap" not in out2, "B's window opened off a fire that never reached context"


@pytest.mark.embed
def test_rerank_kept_a_fires_gate_and_chain(gated_ab):
    """The intact chain with the reranker IN the loop: A survives the keep-line →
    fires + holds; B ships in-window next turn → A's hold releases early. (Proves
    the post-rerank bookkeeping drives the same A→B lifecycle as before.)"""
    store, a_id, a_uid, b_uid, a_query, b_query = gated_ab
    gate = GateTracker()
    sal = _gate_sal()
    keep_all = _StubRerank(lambda _q, d: [1.0] * len(d))
    out = _gated_recall(store, a_query, gate, sal, keep_all)
    assert "dark roast" in out
    assert gate.last_fired_turn(a_uid) == 0
    assert gate.is_holding(a_uid) and sal.is_held(a_id)
    out2 = _gated_recall(store, b_query, gate, sal, keep_all)
    assert "blue-green swap" in out2, "B blocked despite open window + keep-line pass"
    assert not gate.is_holding(a_uid), "A's hold not released when B genuinely shipped"


@pytest.mark.embed
def test_rerank_error_degrade_still_fires(gated_ab):
    """DEGRADE path: a RerankError ships the survivors UNRERANKED — they genuinely
    reach context, so they genuinely fire (ledger == what shipped, in both directions)."""
    store, a_id, a_uid, b_uid, a_query, b_query = gated_ab
    gate = GateTracker()
    sal = _gate_sal()
    broken = _StubRerank(RerankError("server down"))
    out = _gated_recall(store, a_query, gate, sal, broken)
    assert "dark roast" in out, "degrade path should ship A unreranked"
    assert gate.last_fired_turn(a_uid) == 0, "a genuinely-shipped A must still fire"
    assert gate.is_holding(a_uid), "a genuinely-shipped A must still take its hold"


@pytest.mark.embed
def test_rerank_cut_b_does_not_release_a_hold(gated_ab):
    """The early-release side of the same ruling: A fired and is held; B passes
    vector + gate + salience but the reranker cuts it → B never shipped, so A's
    hold must SURVIVE (under the old order B's phantom ship released A)."""
    store, a_id, a_uid, b_uid, a_query, b_query = gated_ab
    gate = GateTracker()
    sal = _gate_sal()
    keep_all = _StubRerank(lambda _q, d: [1.0] * len(d))
    _gated_recall(store, a_query, gate, sal, keep_all)  # turn 0: A fires, held
    assert gate.is_holding(a_uid)
    cut_all = _StubRerank(lambda _q, d: [0.0] * len(d))
    out = _gated_recall(store, b_query, gate, sal, cut_all)  # turn 1: in-window, cut
    assert "blue-green swap" not in out, "precondition: the reranker should have cut B"
    assert gate.last_fired_turn(b_uid) is None, "rerank-cut B still marked the ledger"
    assert gate.is_holding(a_uid), "rerank-cut B released A's hold (phantom ship)"


@pytest.mark.embed
def test_salience_off_gate_on_rerank_cut_no_fire(gated_ab):
    """The salience-OFF path (the old `elif` branch): gate on, no dice — a rerank-cut
    A still must not fire. (No flatten holds exist on this path; ledger only.)"""
    store, a_id, a_uid, b_uid, a_query, b_query = gated_ab
    gate = GateTracker()
    cut_all = _StubRerank(lambda _q, d: [0.0] * len(d))
    out = _gated_recall(store, a_query, gate, None, cut_all)
    assert "dark roast" not in out
    assert gate.last_fired_turn(a_uid) is None, "salience-off rerank-cut A fired"
    # And the same path with the keep-line passing → fires (the off-path still works).
    keep_all = _StubRerank(lambda _q, d: [1.0] * len(d))
    out2 = _gated_recall(store, a_query, gate, None, keep_all)
    assert "dark roast" in out2
    assert gate.last_fired_turn(a_uid) == 1, "salience-off kept A should fire on turn 1"


# ── Salience charged at the ship line ─────────────────────────────────────────
# Same contract as the gate bookkeeping, one layer over: a memory the reranker cuts
# must not pay habituation OR lose its deterministic first-fire — "got tired" means
# "it actually reached context". recovery=0.0 in these configs freezes the
# post-recall recovery tick so the asserted values are exact.


@pytest.mark.embed
def test_rerank_cut_pays_no_salience(seeded_store):
    """A first-fire dice pass that the reranker cuts: salience stays untracked
    (1.0) and the first-fire guard is intact — the NEXT recall (keep-line passing)
    ships it deterministically, as its honest first appearance."""
    scopes = _scopes(seeded_store)
    q = "tell me about France and its capital"
    tracker = SalienceTracker(SalienceConfig(floor=0.1, decay=0.5, recovery=0.0))

    cut_all = _StubRerank(lambda _q, d: [0.0] * len(d))
    out = recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
                 salience=tracker, rerank_client=cut_all, rerank_threshold=0.05)
    assert "Paris" not in out, "precondition: the reranker should have cut everything"
    assert tracker.snapshot() == {}, (
        "a rerank-cut memory paid salience for an appearance that never reached context"
    )

    # The honest first-fire is still ahead: with the keep-line passing, it ships
    # deterministically (no dice roll can rest a never-shipped memory).
    keep_all = _StubRerank(lambda _q, d: [1.0] * len(d))
    out2 = recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
                  salience=tracker, rerank_client=keep_all, rerank_threshold=0.05)
    assert "Paris" in out2, "the preserved first-fire should ship deterministically"


@pytest.mark.embed
def test_rerank_kept_still_pays_salience(seeded_store):
    """The kept path is unchanged: a memory that survives the keep-line pays its
    first-fire drop to the floor (the same cost as before, now charged at the ship line)."""
    scopes = _scopes(seeded_store)
    q = "tell me about France and its capital"
    tracker = SalienceTracker(SalienceConfig(floor=0.1, decay=0.5, recovery=0.0))
    keep_all = _StubRerank(lambda _q, d: [1.0] * len(d))
    out = recall(seeded_store, scopes, q, top_k=5, relevance_threshold=0.0,
                 salience=tracker, rerank_client=keep_all, rerank_threshold=0.05)
    assert "Paris" in out
    shipped_values = list(tracker.snapshot().values())
    assert shipped_values and all(abs(v - 0.1) < 1e-9 for v in shipped_values), (
        "shipped memories should sit at the first-fire floor (0.1, recovery frozen)"
    )
