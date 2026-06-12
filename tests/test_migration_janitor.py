"""
test_migration_janitor.py — the hub cleans up after a hard-killed
migration, and the cleanup can never eat real data.

The gap: the re-embed worker is a daemon thread (killed with no finally on
Ctrl-C / kill / power loss), and reembed_all's stale-temp cleanup only ran at
the start of the NEXT migration — so a mid-migration stop left mig-* temp
collections dangling. Worse than a disk leak: is_scope_enabled defaults True,
so live recall swept the phantoms every message.

The fix under test: reembed_all writes a MANIFEST sidecar (migration_state.json)
before creating any temp; the boot/shutdown janitor (reap_migration_temps) acts
ONLY on manifest-listed names —
  - base scope EXISTS  → pre-commit crash, temp possibly partial → reap it.
  - base scope MISSING → mid-commit crash, temp is the ONLY copy → finish the
    rename (recovery — a deliberate design ruling).
  - anything NOT in the manifest is NEVER touched, whatever its name.

Tiering: ALL COLD — fake embedding function + stub embed client; no 5559.
"""

from __future__ import annotations

import json
from pathlib import Path

import chromadb
import pytest

from src.embedding_client import EmbeddingError
from src.memory_store import (
    HNSW_SYNC_THRESHOLD,
    MIGRATION_TEMP_PREFIX,
    MemoryStore,
    migration_temp_name,
)

_FAKE_MODEL = "fake-janitor-test"


class _FakeEF(chromadb.EmbeddingFunction):
    """Deterministic tiny embedder — enough to build an index, no server.
    (Same idiom as test_hnsw_sync's _FakeEF; self-contained per suite norm.)"""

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
        return "fake-janitor-test"


class _StubEmbedClient:
    """Stands in for EmbeddingClient inside reembed_all (only embed_batch is
    reached, via ExternalEmbeddingFunction). Optionally spies on whether the
    migration manifest existed WHILE embedding ran, and can be told to fail."""

    def __init__(self, manifest_path: Path | None = None, fail: bool = False):
        self.base_url = "http://stub:0"
        self._manifest_path = manifest_path
        self._fail = fail
        self.saw_manifest_during_embed = False

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self._manifest_path is not None and self._manifest_path.exists():
            self.saw_manifest_during_embed = True
        if self._fail:
            raise EmbeddingError("stub endpoint down (deliberate)")
        return [[(abs(hash(t)) >> (i * 4) & 0xF) / 15.0 for i in range(8)] for t in texts]


def _cold_store(mem: Path) -> MemoryStore:
    """A MemoryStore over a throwaway dir, no real embedder (test_hnsw_sync's
    __new__ bypass idiom, extended with the migration-manifest sidecar path)."""
    mem.mkdir(parents=True, exist_ok=True)
    store = MemoryStore.__new__(MemoryStore)
    store._memory_dir = str(mem)
    store._client = chromadb.PersistentClient(path=str(mem))
    store._scopes = {}
    store._embedding_fn = _FakeEF()
    store._embedding_model = _FAKE_MODEL
    store._embedding_dim = 8
    store._uid_index = None
    store._uid_factory = lambda: "testuid"
    store._scope_state_path = mem / "scope_state.json"
    store._migration_state_path = mem / "migration_state.json"
    return store


def _mk_collection(store: MemoryStore, name: str, docs: tuple[str, ...] = ("d one", "d two")):
    """Create a collection with a couple of docs, embedded by the fake EF."""
    col = store._client.create_collection(
        name=name,
        embedding_function=_FakeEF(),
        configuration={"hnsw": {"space": "cosine", "sync_threshold": HNSW_SYNC_THRESHOLD}},
        metadata={"embedding_model": _FAKE_MODEL, "embedding_dim": 8},
    )
    col.add(
        ids=[f"id{i}" for i in range(len(docs))],
        documents=list(docs),
        # Real memories always carry stamped metadata (timestamp, mem_uid);
        # Chroma rejects an EMPTY metadata dict on add, so mirror reality.
        metadatas=[{"timestamp": f"2026-06-10T0{i}:00:00"} for i in range(len(docs))],
    )
    return col


def _write_manifest(store: MemoryStore, scopes: list[str], phase: str) -> None:
    roster = [{"temp": migration_temp_name(s), "scope": s} for s in scopes]
    store._write_migration_manifest(roster, phase=phase)


# ── the janitor: crash-state matrix ──────────────────────────────────────────


def test_no_manifest_is_a_pure_noop(tmp_corpus):
    """No manifest → the janitor touches NOTHING, even a mig-named collection
    (it could be a real user scope — not provably ours). It IS reported."""
    store = _cold_store(tmp_corpus / "mem")
    _mk_collection(store, "notes")
    _mk_collection(store, "mig-velvet")  # a real scope with an unlucky name

    out = store.reap_migration_temps()

    assert out["reaped"] == [] and out["recovered"] == [] and out["errors"] == {}
    assert out["unclaimed"] == ["mig-velvet"]
    assert set(store.list_scopes()) == {"notes", "mig-velvet"}


def test_precommit_crash_reaps_partial_temp(tmp_corpus):
    """Kill mid-RE-EMBED: original intact, temp possibly partial → temp reaped,
    original untouched, manifest cleared."""
    store = _cold_store(tmp_corpus / "mem")
    _mk_collection(store, "notes", ("real one", "real two", "real three"))
    _mk_collection(store, "mig-notes", ("half-built copy",))  # partial temp
    _write_manifest(store, ["notes"], phase="embed")

    out = store.reap_migration_temps()

    assert out["reaped"] == ["mig-notes"]
    assert out["recovered"] == [] and out["errors"] == {}
    assert store.list_scopes() == ["notes"]
    assert store._client.get_collection(name="notes").count() == 3, "original lost rows!"
    assert not store._migration_state_path.exists(), "manifest should clear after a clean pass"


def test_midcommit_crash_recovers_orphan(tmp_corpus):
    """Kill mid-COMMIT (original dropped, temp not yet renamed): the temp is the
    ONLY copy → janitor finishes the rename. Design ruling: rename it back
    into place, never delete."""
    store = _cold_store(tmp_corpus / "mem")
    _mk_collection(store, "mig-notes", ("the only copy A", "the only copy B"))
    _write_manifest(store, ["notes"], phase="commit")

    out = store.reap_migration_temps()

    assert out["recovered"] == ["notes"]
    assert out["reaped"] == [] and out["errors"] == {}
    assert store.list_scopes() == ["notes"], "orphan temp should now BE the scope"
    col = store._client.get_collection(name="notes")
    assert col.count() == 2
    assert set(col.get()["ids"]) == {"id0", "id1"}, "recovered scope lost rows!"
    assert not store._migration_state_path.exists()


def test_mixed_crash_state_reaps_and_recovers(tmp_corpus):
    """Kill mid-DROP-loop: some originals already dropped, some not. Each temp
    resolves independently — existing base → reap, missing base → recover."""
    store = _cold_store(tmp_corpus / "mem")
    _mk_collection(store, "alpha", ("alpha original",))
    _mk_collection(store, "mig-alpha", ("alpha new-model copy",))
    _mk_collection(store, "mig-beta", ("beta only copy",))  # 'beta' already dropped
    _write_manifest(store, ["alpha", "beta"], phase="commit")

    out = store.reap_migration_temps()

    assert out["reaped"] == ["mig-alpha"]
    assert out["recovered"] == ["beta"]
    assert set(store.list_scopes()) == {"alpha", "beta"}
    assert not store._migration_state_path.exists()


def test_unclaimed_mig_scope_survives_a_real_cleanup(tmp_corpus):
    """The manifest is the ONLY authority: alongside a genuine cleanup, a
    mig-named collection NOT in the manifest is left alone."""
    store = _cold_store(tmp_corpus / "mem")
    _mk_collection(store, "alpha", ("original",))
    _mk_collection(store, "mig-alpha", ("stale temp",))
    _mk_collection(store, "mig-velvet", ("REAL user scope, unlucky name",))
    _write_manifest(store, ["alpha"], phase="embed")

    out = store.reap_migration_temps()

    assert out["reaped"] == ["mig-alpha"]
    assert out["unclaimed"] == ["mig-velvet"]
    assert "mig-velvet" in store.list_scopes(), "janitor ate a real scope!"
    assert store._client.get_collection(name="mig-velvet").count() == 1


def test_manifest_listing_a_never_created_temp_is_fine(tmp_corpus):
    """Kill BEFORE the first temp was created (manifest written first by design):
    nothing to do, manifest cleared, no errors."""
    store = _cold_store(tmp_corpus / "mem")
    _mk_collection(store, "notes")
    _write_manifest(store, ["notes"], phase="embed")

    out = store.reap_migration_temps()

    assert out["reaped"] == [] and out["recovered"] == [] and out["errors"] == {}
    assert store.list_scopes() == ["notes"]
    assert not store._migration_state_path.exists()


def test_corrupt_manifest_touches_nothing(tmp_corpus):
    """A corrupt manifest must make the janitor do NOTHING (it may not guess at
    temp names) — and the file is kept for forensics, not silently deleted."""
    store = _cold_store(tmp_corpus / "mem")
    _mk_collection(store, "mig-notes", ("could be anything",))
    store._migration_state_path.write_text("{not json", encoding="utf-8")

    out = store.reap_migration_temps()

    assert out["reaped"] == [] and out["recovered"] == []
    assert store.list_scopes() == ["mig-notes"]
    assert store._migration_state_path.exists(), "corrupt manifest should be kept"


def test_janitor_is_idempotent(tmp_corpus):
    """A second pass after a clean one finds no manifest and changes nothing."""
    store = _cold_store(tmp_corpus / "mem")
    _mk_collection(store, "mig-notes", ("only copy",))
    _write_manifest(store, ["notes"], phase="commit")

    first = store.reap_migration_temps()
    second = store.reap_migration_temps()

    assert first["recovered"] == ["notes"]
    assert second == {"reaped": [], "recovered": [], "unclaimed": [], "errors": {}}
    assert store.list_scopes() == ["notes"]


# ── reembed_all: the manifest lifecycle (cold, stub client) ──────────────────


def test_reembed_writes_manifest_in_flight_and_clears_on_success(tmp_corpus):
    """The manifest exists WHILE the migration embeds (the spy proves the
    write-before-create ordering) and is gone after a successful commit."""
    mem = tmp_corpus / "mem"
    store = _cold_store(mem)
    _mk_collection(store, "notes", ("memory one", "memory two"))
    stub = _StubEmbedClient(manifest_path=store._migration_state_path)

    result = store.reembed_all(stub, "stub-new-model", 8)

    assert result == {"migrated": 1, "memories": 2}
    assert stub.saw_manifest_during_embed, (
        "manifest was NOT on disk while the migration embedded — a hard kill "
        "in that window would leave the janitor blind"
    )
    assert not store._migration_state_path.exists(), "manifest must clear on success"
    assert store.list_scopes() == ["notes"]
    assert not any(s.startswith(MIGRATION_TEMP_PREFIX) for s in store.list_scopes())


def test_failed_reembed_rolls_back_and_clears_manifest(tmp_corpus):
    """An endpoint failure mid-migration rolls back (pre-existing behavior) AND
    clears the manifest — a clean rollback leaves nothing for the janitor."""
    store = _cold_store(tmp_corpus / "mem")
    _mk_collection(store, "notes", ("memory one", "memory two"))

    with pytest.raises(EmbeddingError):
        store.reembed_all(_StubEmbedClient(fail=True), "stub-new-model", 8)

    assert store.list_scopes() == ["notes"], "rollback must leave the corpus intact"
    assert store._client.get_collection(name="notes").count() == 2
    assert not store._migration_state_path.exists(), (
        "clean rollback should clear the manifest (a kept manifest is for DIRTY rollbacks)"
    )


def test_crashed_reembed_leaves_manifest_the_janitor_can_act_on(tmp_corpus):
    """End-to-end crash simulation: plant on disk EXACTLY what a dead daemon
    thread leaves behind (a partial temp + the manifest, NO rollback ran), then
    prove a FRESH store's janitor — the next boot — cleans up from the manifest
    alone."""
    mem = tmp_corpus / "mem"
    store = _cold_store(mem)
    _mk_collection(store, "notes", ("survives the crash",))

    # Simulate the hard kill: leave a temp + manifest on disk with NO rollback,
    # exactly what a dead daemon thread leaves behind.
    _mk_collection(store, "mig-notes", ("partial work",))
    _write_manifest(store, ["notes"], phase="embed")
    del store  # the "process died"

    reborn = _cold_store(mem)  # next boot
    out = reborn.reap_migration_temps()

    assert out["reaped"] == ["mig-notes"]
    assert reborn.list_scopes() == ["notes"]
    assert not reborn._migration_state_path.exists()


# ── lifespan wiring (api-level, cold) ────────────────────────────────────────


def test_lifespan_fires_boot_then_shutdown(monkeypatch):
    """The lifespan owner runs the boot sweep on entry and the shutdown sweep on
    exit — the contract the deprecated @app.on_event startup half never had."""
    import src.api as api
    from fastapi.testclient import TestClient

    calls: list[str] = []
    monkeypatch.setattr(api, "_index_maintenance", lambda: calls.append("boot"))
    monkeypatch.setattr(api, "_shutdown_sweep", lambda: calls.append("shutdown"))

    with TestClient(api.app):
        assert calls == ["boot"], "boot sweep should run before serving"
    assert calls == ["boot", "shutdown"], "shutdown sweep should run on graceful exit"


def test_lifespan_real_sweeps_run_cold_and_surface_on_health(tmp_corpus):
    """The REAL boot + shutdown sweeps run end-to-end against a cold store (no
    embed server): boot janitor result lands in index_health, shutdown sweep
    completes without error. Also pins the skip-while-reembedding guard."""
    import src.api as api
    from fastapi.testclient import TestClient

    cold = _cold_store(tmp_corpus / "mem")
    _mk_collection(cold, "mig-notes", ("only copy",))
    _write_manifest(cold, ["notes"], phase="commit")

    saved = api.store
    api.store = cold
    try:
        with TestClient(api.app):
            # Boot janitor ran inside lifespan entry and recovered the orphan.
            assert api.index_health.boot_mig["recovered"] == ["notes"]
            assert cold.list_scopes() == ["notes"]
        # Shutdown sweep ran on exit (janitor no-op + flush) without raising.
    finally:
        api.store = saved


def test_scopes_endpoint_isolates_unreadable_scope(tmp_corpus):
    """Found live during recovery testing: ONE unopenable scope must not
    500 the whole /scopes listing — the genuine recovery aftermath (recovered
    scope on the TARGET model, config still on the old one) hits exactly this,
    and /scopes is the page that explains the problem. The sick scope stays
    LISTED (count -1 sentinel, error in the parallel map) so it remains
    deletable/toggleable from the UI."""
    import src.api as api
    from fastapi.testclient import TestClient

    store = _cold_store(tmp_corpus / "mem")
    _mk_collection(store, "healthy", ("fine",))
    # Stamp a scope with a DIFFERENT model than the store runs — open_scope's
    # model guard refuses it (ModelMismatchError), the post-recovery shape.
    col = store._client.create_collection(
        name="recovered-on-new-model",
        embedding_function=_FakeEF(),
        configuration={"hnsw": {"space": "cosine", "sync_threshold": HNSW_SYNC_THRESHOLD}},
        metadata={"embedding_model": "some-other-model", "embedding_dim": 8},
    )
    col.add(ids=["x"], documents=["stranded on the new model"],
            metadatas=[{"timestamp": "2026-06-10T02:37:00"}])

    saved = api.store
    api.store = store
    try:
        r = TestClient(api.app).get("/scopes")
        assert r.status_code == 200, f"one sick scope 500'd the listing: {r.text}"
        body = r.json()
        assert body["scopes"]["healthy"] == 1, "healthy scope must count normally"
        assert body["scopes"]["recovered-on-new-model"] == -1, "sick scope: -1 sentinel"
        assert "recovered-on-new-model" in body["errors"]
        assert "healthy" not in body["errors"]
        assert "recovered-on-new-model" in body["enabled"], "must stay toggleable"
    finally:
        api.store = saved


def test_shutdown_sweep_skips_while_reembed_running(monkeypatch):
    """An in-flight re-embed makes the shutdown sweep a pure no-op: the daemon
    worker dies with the process and the boot janitor owns the cleanup."""
    import src.api as api

    monkeypatch.setattr(api.reembed_job, "is_running", lambda: True)
    sentinel = object()

    def _boom():
        raise AssertionError("sweep must not touch the store while re-embedding")

    monkeypatch.setattr(api.store, "reap_migration_temps", _boom, raising=False)
    monkeypatch.setattr(api.store, "force_flush_indexes", _boom, raising=False)

    api._shutdown_sweep()  # must return without calling either
    assert sentinel is not None  # explicit: reaching here IS the assertion
