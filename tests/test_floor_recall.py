"""
test_floor_recall.py — per-memory relevance-threshold floor.

COLD half: the effective_threshold()/memory_floor() resolution cells — the design
truth table, rendered cell by cell (pure math, no embed server).

EMBED half: the floor through the live recall() pipeline, the store write-paths,
and the API surface (/floor-toggle, /memory/meta, /probe fidelity). Floors are
derived from MEASURED distances, never magic constants — some models' distance
bands are high + compressed (e.g. ~0.43–0.65), so an absolute cutoff in a test is
a flake waiting to happen. Each test probes the real distance first and sets the
floor just past it.

The suppression-notice contract is load-bearing here: a floor cut is an
IRRELEVANCE judgment (the same family as the global-threshold cut and the
reranker cut) — it must NEVER set suppressed_any, and floor-cuts-everything with
nothing else shipping must be a pure pass-through (recall() returns "").
"""

from __future__ import annotations

import random

import pytest

from src.recall import effective_threshold, memory_floor, recall
from src.salience import SalienceConfig, SalienceTracker

SCOPE = "verifyfloor"
SCOPE_SOLO = "verifyfloorsolo"

# The failure shape this feature exists for: a SHORT keyword-heavy memory that
# generic filler words embed near, plus a long-prose sibling on a distinct topic.
SHORT_TEXT = "Banana stand test memory."
LONG_TEXT = (
    "The production deploy runs through the blue-green swap script, "
    "never a direct push."
)
GENERIC_QUERY = "okay just a quick test here"
LONG_QUERY = "how do we ship the production deploy"


# ── COLD: the resolution rule (the design truth-table cells) ────────────────


def _hit(floor=None) -> dict:
    """A minimal query()-shaped result carrying an optional relevance_floor."""
    meta = {} if floor is None else {"relevance_floor": floor}
    return {"id": "test-hit", "metadata": meta}


def test_no_floor_uses_global():
    assert effective_threshold(_hit(), 0.3, floor_enabled=True) == 0.3


def test_floor_below_global_is_inactive():
    # max() picks the global — a floor can never LOOSEN a memory's bar.
    assert effective_threshold(_hit(0.2), 0.5, floor_enabled=True) == 0.5


def test_floor_above_global_binds():
    assert effective_threshold(_hit(0.55), 0.3, floor_enabled=True) == 0.55


def test_master_off_ignores_floor():
    # The ONE switch: with the mode off, the floor value lies dormant.
    assert effective_threshold(_hit(0.9), 0.3, floor_enabled=False) == 0.3


def test_global_none_floor_still_binds():
    # No global filter at all, master ON → the floor is this memory's own
    # minimum strictness and still applies (the folded edge cell).
    assert effective_threshold(_hit(0.55), None, floor_enabled=True) == 0.55


def test_global_none_no_floor_means_no_filter():
    assert effective_threshold(_hit(), None, floor_enabled=True) is None


def test_malformed_floor_degrades_to_global():
    # A record that slipped the store validation must degrade, never crash.
    assert memory_floor(_hit("banana")) is None
    assert effective_threshold(_hit("banana"), 0.3, floor_enabled=True) == 0.3


def test_out_of_range_floor_degrades():
    assert memory_floor(_hit(1.5)) is None
    assert memory_floor(_hit(-0.2)) is None
    assert effective_threshold(_hit(1.5), 0.3, floor_enabled=True) == 0.3


# ── EMBED: store write-path validation (the chokepoint, both routes) ────────


@pytest.mark.embed
def test_store_validates_floor_on_both_write_paths(live_store):
    """add(metadata=) and update_metadata share _validate_floor: (0,1] sets,
    0 clears (the max() identity), out-of-range raises (→ HTTP 400)."""
    mid = live_store.add(SCOPE, SHORT_TEXT, metadata={"relevance_floor": 0.55})
    meta = next(m for m in live_store.list_all(SCOPE) if m["id"] == mid)["metadata"]
    assert meta["relevance_floor"] == 0.55

    # 0 CLEARS — the float's honest "" (explicit-None Chroma merge under the hood).
    assert live_store.update_metadata(SCOPE, mid, relevance_floor=0)
    meta = next(m for m in live_store.list_all(SCOPE) if m["id"] == mid)["metadata"]
    assert meta.get("relevance_floor") is None

    # Out-of-range raises on BOTH paths (the gate raise-pattern, not a clamp).
    with pytest.raises(ValueError):
        live_store.update_metadata(SCOPE, mid, relevance_floor=1.5)
    with pytest.raises(ValueError):
        live_store.add(SCOPE, "Another memory entirely.", metadata={"relevance_floor": -3})


@pytest.mark.embed
def test_floor_survives_content_edit(live_store):
    """edit_content re-keys (content-hash ID) but carries metadata forward — the
    floor must ride along, like mem_uid does."""
    mid = live_store.add(SCOPE, SHORT_TEXT, metadata={"relevance_floor": 0.6})
    new_id = live_store.edit_content(SCOPE, mid, SHORT_TEXT + " Edited.")
    assert new_id != mid
    meta = next(m for m in live_store.list_all(SCOPE) if m["id"] == new_id)["metadata"]
    assert meta["relevance_floor"] == 0.6


# ── EMBED: the floor through the live recall() pipeline ─────────────────────


@pytest.fixture
def floored_corpus(live_store, require_embed):
    """Short keyword memory + long-prose sibling. Returns the store, both ids,
    and the MEASURED distance of the short memory for the generic query (the
    basis every test derives its floor from — no magic cutoffs)."""
    short_id = live_store.add(SCOPE, SHORT_TEXT)
    long_id = live_store.add(SCOPE, LONG_TEXT)
    hits = live_store.query(SCOPE, GENERIC_QUERY, top_k=5)
    d_short = next(h["distance"] for h in hits if h["id"] == short_id)
    return live_store, short_id, long_id, d_short


def _floor_past(distance: float) -> float:
    """A floor whose cutoff sits just INSIDE the measured distance → cuts it."""
    return min(1.0, round(1.0 - distance + 0.02, 4))


@pytest.mark.embed
def test_floor_cuts_generic_query_master_on(floored_corpus):
    """THE ticket's acceptance case: the short memory no longer fires on a generic
    word once its floor is set — while the master toggle is what arms it."""
    store, short_id, long_id, d_short = floored_corpus
    store.update_metadata(SCOPE, short_id, relevance_floor=_floor_past(d_short))

    # Master ON → the floor bites (global 0.0 = accept-all, so ONLY the floor cuts).
    out = recall(store, [SCOPE], GENERIC_QUERY, top_k=5,
                 relevance_threshold=0.0, floor_enabled=True)
    assert "Banana stand" not in out, "floored memory shipped on a generic query"

    # Master OFF → byte-identical to the pre-floor behavior: the floor lies dormant.
    out_off = recall(store, [SCOPE], GENERIC_QUERY, top_k=5,
                     relevance_threshold=0.0, floor_enabled=False)
    assert "Banana stand" in out_off, "dormant floor cut a memory with the mode off"


@pytest.mark.embed
def test_unfloored_sibling_unaffected(floored_corpus):
    """The floor is surgical: tightening the short memory must not disturb the
    long-prose sibling's own recall under the global bar."""
    store, short_id, long_id, d_short = floored_corpus
    store.update_metadata(SCOPE, short_id, relevance_floor=_floor_past(d_short))
    out = recall(store, [SCOPE], LONG_QUERY, top_k=5,
                 relevance_threshold=0.3, floor_enabled=True)
    assert "blue-green swap" in out, "an unfloored sibling was disturbed by the mode"


@pytest.mark.embed
def test_raised_global_outranks_low_floor(floored_corpus):
    """The auto-inherit contract: a floor BELOW the global does nothing — max()
    picks the global, so the global slider always means something."""
    store, short_id, long_id, d_short = floored_corpus
    # A floor so low its cutoff accepts everything…
    store.update_metadata(SCOPE, short_id, relevance_floor=0.01)
    # …under a global high enough to cut the generic match. max() must pick global.
    out = recall(store, [SCOPE], GENERIC_QUERY, top_k=5,
                 relevance_threshold=_floor_past(d_short), floor_enabled=True)
    assert "Banana stand" not in out, "a low floor swallowed a stricter global (max() broken)"


@pytest.mark.embed
def test_floor_cuts_everything_pure_passthrough(live_store):
    """The empty-block cell: floor cuts the ONLY match, nothing else ships → recall
    returns "" — no block, no end-marker, no suppression notice. A floor cut is an
    irrelevance judgment, NOT a salience suppression (salience runs ON here to
    prove the pass-through isn't an artifact of salience being absent)."""
    sid = live_store.add(SCOPE_SOLO, SHORT_TEXT)
    d = live_store.query(SCOPE_SOLO, GENERIC_QUERY, top_k=1)[0]["distance"]
    live_store.update_metadata(SCOPE_SOLO, sid, relevance_floor=_floor_past(d))
    random.seed(0)
    sal = SalienceTracker(SalienceConfig(floor=0.1, decay=0.5, recovery=0.1))
    out = recall(live_store, [SCOPE_SOLO], GENERIC_QUERY, top_k=5,
                 relevance_threshold=0.0, floor_enabled=True, salience=sal)
    assert out == "", "floor-cuts-everything must be a pure pass-through"


@pytest.mark.embed
def test_forced_memory_bypasses_floor(floored_corpus):
    """Force reaches past every gate — a /force-summoned memory ships in its
    <forced-references> block regardless of its floor (the force path never
    enters the Stage-2 filter). Designed, not accidental."""
    store, short_id, long_id, d_short = floored_corpus
    store.update_metadata(SCOPE, short_id, relevance_floor=_floor_past(d_short))
    out = recall(store, [SCOPE], GENERIC_QUERY, top_k=5,
                 relevance_threshold=0.0, floor_enabled=True,
                 forced_mem_ids={short_id})
    assert "<forced-references>" in out
    assert "Banana stand" in out, "a forced memory was blocked by its own floor"


@pytest.mark.embed
def test_malformed_stored_floor_degrades_in_recall(floored_corpus):
    """A malformed floor planted UNDER the store's validation (raw Chroma write —
    the slipped-through record) degrades to the global at recall, never crashes
    the hot path (the _resolve_gate_spec belt-and-suspenders)."""
    store, short_id, long_id, d_short = floored_corpus
    col = store.open_scope(SCOPE)
    got = col.get(ids=[short_id], include=["metadatas"])
    meta = dict(got["metadatas"][0] or {})
    meta["relevance_floor"] = "banana"
    col.update(ids=[short_id], metadatas=[meta])

    out = recall(store, [SCOPE], GENERIC_QUERY, top_k=5,
                 relevance_threshold=0.0, floor_enabled=True)
    assert "Banana stand" in out, "malformed floor should degrade to global (accept-all)"


# ── EMBED: the API surface (/floor-toggle, /memory/meta, /probe fidelity) ───


@pytest.mark.embed
def test_floor_toggle_endpoint_health_roundtrip(api_client):
    """/floor-toggle flips the live mode and /health reports it (the master switch
    on the Controls threshold card). State restored so nothing leaks downstream."""
    import src.api as api_mod

    orig = api_mod.service_state.relevance_floor_enabled
    try:
        r = api_client.post("/floor-toggle", json={"enabled": True})
        assert r.status_code == 200 and r.json()["ok"]
        assert api_client.get("/health").json()["relevance_floor_enabled"] is True

        r = api_client.post("/floor-toggle", json={"enabled": False})
        assert r.status_code == 200 and r.json()["ok"]
        assert api_client.get("/health").json()["relevance_floor_enabled"] is False
    finally:
        api_mod.service_state.relevance_floor_enabled = orig


@pytest.mark.embed
def test_memory_meta_floor_roundtrip_api(api_client):
    """The write-through loop over the wire: set → persists in metadata; 0 → clears;
    out-of-range → HTTP 400 with the reason (the store chokepoint surfaced)."""
    seed = api_client.post("/seed", json={"scope": SCOPE, "content": SHORT_TEXT}).json()
    mid = seed["id"]

    r = api_client.post("/memory/meta",
                        json={"scope": SCOPE, "id": mid, "relevance_floor": 0.6})
    assert r.status_code == 200 and r.json()["ok"]
    mems = api_client.get(f"/memories?scope={SCOPE}").json()["memories"]
    meta = next(m for m in mems if m["id"] == mid)["metadata"]
    assert meta["relevance_floor"] == 0.6

    r = api_client.post("/memory/meta",
                        json={"scope": SCOPE, "id": mid, "relevance_floor": 0})
    assert r.status_code == 200 and r.json()["ok"]
    mems = api_client.get(f"/memories?scope={SCOPE}").json()["memories"]
    meta = next(m for m in mems if m["id"] == mid)["metadata"]
    assert meta.get("relevance_floor") is None, "0 must CLEAR the floor"

    r = api_client.post("/memory/meta",
                        json={"scope": SCOPE, "id": mid, "relevance_floor": 1.5})
    assert r.status_code == 400, "out-of-range floor must 400, not clamp or 500"


@pytest.mark.embed
def test_probe_matches_production_floor_fidelity(api_client):
    """THE probe-fidelity landmine test: /probe must judge each hit by the SAME bar
    production recall uses. With the mode on and a near-1 floor, the memory's own
    verbatim query must show passes=False (+ the floor and effective bar surfaced);
    with the mode off, the same probe passes and the floor field is null — so the
    rerank score-board (which feeds on these PASS-hits) inherits the truth."""
    import src.api as api_mod

    orig_thr = api_mod.service_state.relevance_threshold
    orig_floor = api_mod.service_state.relevance_floor_enabled
    try:
        seed = api_client.post("/seed", json={"scope": SCOPE, "content": SHORT_TEXT}).json()
        mid = seed["id"]
        api_client.post("/threshold", json={"threshold": 0.0})  # global: accept-all

        # Measure the GENERIC query's real distance first (mode off) — the floor is
        # derived from it, not a magic constant. NOTE: a verbatim query embeds
        # at distance ≈ 0 and legitimately clears ANY floor — hence the generic query.
        api_client.post("/floor-toggle", json={"enabled": False})
        probe = api_client.post("/probe", json={"query": GENERIC_QUERY}).json()
        hit = next(h for h in probe["hits"] if h["content"] == SHORT_TEXT)
        assert hit["passes"] is True, "accept-all global should pass everything"
        floor = _floor_past(hit["distance"])
        api_client.post("/memory/meta",
                        json={"scope": SCOPE, "id": mid, "relevance_floor": floor})

        # Mode ON → the hit is judged against ITS floor, not the global (0.0).
        api_client.post("/floor-toggle", json={"enabled": True})
        probe = api_client.post("/probe", json={"query": GENERIC_QUERY}).json()
        assert probe["floor_enabled"] is True
        hit = next(h for h in probe["hits"] if h["content"] == SHORT_TEXT)
        assert hit["floor"] == floor
        assert hit["effective_threshold"] == floor
        assert hit["passes"] is False, "/probe showed a PASS production would cut"

        # Mode OFF → same probe passes at the accept-all global; floor field null.
        api_client.post("/floor-toggle", json={"enabled": False})
        probe = api_client.post("/probe", json={"query": GENERIC_QUERY}).json()
        assert probe["floor_enabled"] is False
        hit = next(h for h in probe["hits"] if h["content"] == SHORT_TEXT)
        assert hit["floor"] is None
        assert hit["effective_threshold"] == 0.0
        assert hit["passes"] is True
    finally:
        api_mod.service_state.relevance_threshold = orig_thr
        api_mod.service_state.relevance_floor_enabled = orig_floor
