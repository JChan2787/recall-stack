"""
test_hnsw_sync.py — the HNSW index actually syncs to disk at small-corpus scale.

The bug: every scope was created under Chroma 1.4.1's default sync_threshold=1000.
The corpus is ~50x smaller, so the index NEVER syncs to disk → a long-lived
service that disturbs the un-synced segment raises "Nothing found on disk" and
recall silently dies until restart. The fix: stamp a low sync_threshold at
creation (HNSW_SYNC_THRESHOLD) and flip existing scopes down via modify().

THE ACCEPTANCE INSTRUMENT (from the original investigation): the `max_seq_id` table
in chroma.sqlite3 gains a row for a scope's VECTOR segment once the index has
synced to disk. The live fragile signature was 0 VECTOR segments in max_seq_id.

Tiering:
  - test_create_stamps_low_threshold / test_modify_flips_existing / the reaper
    tests are COLD (no embed) — pure config + sqlite bookkeeping.
  - test_writes_under_threshold_sync_to_disk is EMBED-tier (@pytest.mark.embed):
    it does real adds against the live 5559 server, then asserts the VECTOR
    segment materialized into max_seq_id. This is the criterion-#2 proof.
"""

from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path

import chromadb
import pytest

from src.memory_store import HNSW_SYNC_THRESHOLD, MemoryStore


# ── sqlite introspection helper (the acceptance instrument) ──────────────────


def vector_segments_in_max_seq_id(memory_dir: str | Path) -> int:
    """How many VECTOR (HNSW) segments have a max_seq_id row == have synced to
    disk. The fragile signature is 0; the fix makes this >= 1 after writes."""
    db = Path(memory_dir) / "chroma.sqlite3"
    if not db.exists():
        return 0
    con = sqlite3.connect(str(db))
    try:
        segs = con.execute("SELECT id, scope FROM segments").fetchall()
        synced = {r[0] for r in con.execute("SELECT segment_id FROM max_seq_id")}
    finally:
        con.close()
    return sum(1 for sid, scope in segs if scope == "VECTOR" and sid in synced)


def stored_sync_threshold(memory_dir: str | Path, scope: str) -> int | None:
    """Read the persisted sync_threshold off a scope's collection configuration."""
    client = chromadb.PersistentClient(path=str(memory_dir))
    col = client.get_collection(name=scope)
    return ((col.configuration or {}).get("hnsw") or {}).get("sync_threshold")


def vector_seq_id(memory_dir: str | Path, scope: str) -> int | None:
    """The max_seq_id VALUE for a scope's VECTOR segment (not just presence). A
    flush ADVANCES this; a stale post-add segment leaves it frozen."""
    db = Path(memory_dir) / "chroma.sqlite3"
    if not db.exists():
        return None
    con = sqlite3.connect(str(db))
    try:
        row = con.execute(
            "SELECT m.seq_id FROM max_seq_id m "
            "JOIN segments s ON s.id = m.segment_id "
            "JOIN collections c ON c.id = s.collection "
            "WHERE c.name = ? AND s.scope = 'VECTOR'",
            (scope,),
        ).fetchone()
    finally:
        con.close()
    return row[0] if row else None


# ── COLD: config stamping (no embed) ─────────────────────────────────────────


def test_constant_is_well_under_default():
    """The fix value must be far below Chroma's 1000 default to ever trip."""
    assert HNSW_SYNC_THRESHOLD < 1000
    assert HNSW_SYNC_THRESHOLD >= 1  # a 0 would flush every write (pathological)


@pytest.mark.embed
def test_create_stamps_low_threshold(live_store, tmp_corpus):
    """A scope created via open_scope carries the low sync_threshold, NOT 1000."""
    live_store.open_scope("freshscope")
    stored = stored_sync_threshold(live_store._memory_dir, "freshscope")
    assert stored == HNSW_SYNC_THRESHOLD, (
        f"new scope pinned at {stored}, expected {HNSW_SYNC_THRESHOLD}"
    )


@pytest.mark.embed
def test_under_threshold_scope_does_NOT_auto_sync(live_store):
    """The bug's mechanism, pinned: a scope with FEWER than sync_threshold writes
    never crosses the rolling counter, so it does NOT auto-sync. (This is WHY a
    low threshold alone is insufficient.) Guards against a future
    refactor that assumes writes-under-threshold sync on their own."""
    n = max(2, HNSW_SYNC_THRESHOLD // 2)  # below the threshold → never crosses
    for i in range(n):
        live_store.add("undersync", f"memory number {i} about cats, dogs and ships")
    live_store.query("undersync", "cats", top_k=3)
    assert vector_segments_in_max_seq_id(live_store._memory_dir) == 0, (
        "under-threshold writes unexpectedly auto-synced — the rolling-counter "
        "model this fix relies on may have changed; revisit force_flush_indexes()."
    )


@pytest.mark.embed
def test_force_flush_syncs_under_threshold_scope(live_store):
    """CRITERION #2 — the core of the fix. A scope with FEWER than sync_threshold
    memories (a real-world case had just 2) is forced to disk by force_flush_indexes()
    via the pad-write-delete mechanism. Under the old code this scope's index was
    WAL-only forever; after the flush its VECTOR segment is in max_seq_id AND the
    real memories survive (the pads are removed)."""
    ids = [
        live_store.add("flushme", "the bridge streams game state over TCP"),
        live_store.add("flushme", "the exporter needs the legacy locale files deleted for headless mode"),
    ]
    assert live_store.open_scope("flushme").count() == 2
    assert vector_segments_in_max_seq_id(live_store._memory_dir) == 0  # not synced yet

    result = live_store.force_flush_indexes()
    assert result.get("flushme") == "flushed", f"flush result: {result}"

    # The index is now on disk…
    assert vector_segments_in_max_seq_id(live_store._memory_dir) >= 1, (
        "force_flush_indexes did NOT materialize the VECTOR segment — the "
        "silent-empty-recall bug is NOT fixed for an under-threshold scope."
    )
    # …and the real memories survived (pads removed, count back to 2)…
    assert live_store.open_scope("flushme").count() == 2, "pad dummies were not cleaned up"
    # …and no pad leaked into the corpus.
    listed_ids = {m["id"] for m in live_store.list_all("flushme")}
    assert listed_ids == set(ids), "real memories changed / pad leaked"
    assert not any("flush_pad" in i for i in listed_ids)

    # Idempotent: a second flush sees it already synced, does no embed work.
    assert live_store.force_flush_indexes().get("flushme") == "already"


@pytest.mark.embed
def test_post_write_flush_resyncs_a_single_runtime_add(live_store):
    """The gap a low threshold alone leaves: a SINGLE runtime add to an
    already-synced scope leaves the new vector WAL-only (the max_seq_id row exists
    but its seq_id is STALE). flush_scope() must UNCONDITIONALLY re-materialize —
    a 'skip if synced' check would wrongly skip the scope that needs it most.

    The exact question this answers: 'what if I add only 1 memory at runtime?'"""
    md = live_store._memory_dir
    # Build + boot-style flush so the scope starts synced.
    live_store.add("oneadd", "first memory in the scope")
    live_store.add("oneadd", "second memory in the scope")
    live_store.force_flush_indexes()
    synced_seq = vector_seq_id(md, "oneadd")
    assert synced_seq is not None, "scope should be synced after force_flush"

    # The scenario: add exactly ONE memory at runtime.
    live_store.add("oneadd", "the single memory added via GUI at runtime")
    after_add_seq = vector_seq_id(md, "oneadd")
    # The row still exists (so a presence-only check would say 'synced'), but the
    # add did NOT advance it — the new vector is WAL-only. This IS the gap.
    assert after_add_seq == synced_seq, (
        "a +1 add unexpectedly advanced the on-disk seq_id on its own — if the "
        "rolling-counter behavior changed, the post-write flush may be redundant; "
        "revisit."
    )

    # The fix: an unconditional per-scope flush must advance the seq_id.
    assert live_store.flush_scope("oneadd") == "flushed"
    after_flush_seq = vector_seq_id(md, "oneadd")
    assert after_flush_seq > after_add_seq, (
        f"flush_scope did NOT advance the on-disk index past the runtime add "
        f"({after_flush_seq} <= {after_add_seq}) — the single-add gap is NOT closed."
    )

    # The new memory survived (pads cleaned, count == 3, no pad leak).
    assert live_store.open_scope("oneadd").count() == 3
    assert not any("flush_pad" in m["id"] for m in live_store.list_all("oneadd"))


# ── COLD: modify-in-place flips an existing high-threshold scope ─────────────
# Uses a fake embedder so no embed server is needed for the config bookkeeping.


class _FakeEF(chromadb.EmbeddingFunction):
    """Deterministic tiny embedder — enough to build an index, no server."""

    def __init__(self):
        pass

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config):  # noqa: ARG004
        return _FakeEF()

    def _vec(self, d: str):
        h = abs(hash(d))
        return [((h >> (i * 4)) & 0xF) / 15.0 for i in range(8)]

    def __call__(self, input):  # noqa: A002 (Chroma's param name)
        return [self._vec(d) for d in input]

    def embed_documents(self, input):  # noqa: A002
        return [self._vec(d) for d in input]

    def embed_query(self, input):  # noqa: A002
        items = input if isinstance(input, list) else [input]
        return [self._vec(d) for d in items]

    def name(self) -> str:
        return "fake-hnsw-test"


def test_modify_flips_existing_high_threshold(tmp_corpus):
    """Simulate a legacy scope pinned at 1000, then prove modify() drops it to the
    fix value in place (the resync_existing_scopes mechanism, no rebuild)."""
    mem = tmp_corpus / "mem"
    mem.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(mem))
    # Create a scope at the OLD default to recreate the fragile state.
    client.create_collection(
        name="legacy",
        embedding_function=_FakeEF(),
        configuration={"hnsw": {"space": "cosine", "sync_threshold": 1000}},
        metadata={"embedding_model": "fake-hnsw-test", "embedding_dim": 8},
    )
    del client  # release before re-opening through the store
    assert stored_sync_threshold(mem, "legacy") == 1000

    # The store's resync must flip it down. Build a store over the same dir with
    # the fake EF injected so open/modify don't reach a real embed server.
    store = MemoryStore.__new__(MemoryStore)  # bypass __init__'s real embedder
    store._memory_dir = str(mem)
    store._client = chromadb.PersistentClient(path=str(mem))
    store._scopes = {}
    store._embedding_fn = _FakeEF()
    store._embedding_model = "fake-hnsw-test"
    store._embedding_dim = 8

    changed = store.resync_existing_scopes()
    assert "legacy" in changed and changed["legacy"] == 1000
    assert stored_sync_threshold(mem, "legacy") == HNSW_SYNC_THRESHOLD

    # Idempotent: a second call changes nothing.
    assert store.resync_existing_scopes() == {}


# ── COLD: orphan reaper ──────────────────────────────────────────────────────


def test_reaper_removes_only_unreferenced_uuid_dirs(tmp_corpus):
    """The reaper deletes UUID-named dirs absent from segments.id, and ONLY those —
    a live segment dir and a non-UUID dir are both left untouched."""
    mem = tmp_corpus / "mem"
    mem.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(mem))
    col = client.create_collection(
        name="alive",
        embedding_function=_FakeEF(),
        configuration={"hnsw": {"space": "cosine", "sync_threshold": HNSW_SYNC_THRESHOLD}},
        metadata={"embedding_model": "fake-hnsw-test", "embedding_dim": 8},
    )
    col.add(ids=["a", "b"], documents=["live one", "live two"])
    del col, client

    # Discover the LIVE segment dir names so we don't reap them.
    con = sqlite3.connect(str(mem / "chroma.sqlite3"))
    live_ids = {r[0] for r in con.execute("SELECT id FROM segments")}
    con.close()
    assert live_ids, "expected live segments after a real collection"

    # Plant an orphan UUID dir (the residue Chroma leaves on Windows) + a non-UUID
    # dir the reaper must NOT touch.
    orphan = uuid.uuid4().hex
    orphan = str(uuid.UUID(orphan))  # canonical form, matches Chroma's dir naming
    (mem / orphan).mkdir()
    (mem / orphan / "data_level0.bin").write_bytes(b"stale")
    (mem / "not-a-uuid-dir").mkdir()

    store = MemoryStore.__new__(MemoryStore)
    store._memory_dir = str(mem)

    reaped = store.reap_orphan_segment_dirs()

    assert orphan in reaped, "the planted orphan should have been reaped"
    assert not (mem / orphan).exists()
    assert (mem / "not-a-uuid-dir").exists(), "non-UUID dir must be left alone"
    # Live segment dirs (if materialized on disk) must survive.
    for sid in live_ids:
        if (mem / sid).exists():
            assert sid not in reaped
