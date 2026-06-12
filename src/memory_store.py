"""
MemoryStore — scope-based ChromaDB memory storage for recall-stack.

Adapted from SpindL `memory/memory_store.py`, SIMPLIFIED to the
scope-based model:
  - SpindL keys collections by character + tier (general/flashcards/summaries).
    recall-stack keys them by SCOPE — each scope is one Chroma collection (an
    "index / level"). A scope is just a string: "project-notes", "team-docs",
    "reference", etc.
  - Cosine distance (justified deviation from SpindL's l2 default): our
    embed server returns L2-NORMALIZED vectors, so cosine is the natural metric
    and keeps thresholds in the intuitive [0,1] range.
  - Adds the MODEL-MISMATCH GUARD (a high-severity risk if omitted):
    each scope stamps {embedding_model, embedding_dim} in collection metadata;
    a mismatch on open is refused loudly (corpus and query MUST share a model
    or vectors are incomparable).

Lifted verbatim from SpindL: ExternalEmbeddingFunction (the Chroma↔embed bridge)
and the SHA-256 content-hash ID scheme.

NOT lifted (SpindL-specific, out of Phase-1 scope): composite scoring,
dual-metric migration, LLM curation, reflection/flashcards/summaries,
access reinforcement. Phase 1 is the wedge — plain semantic recall over scopes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

import chromadb
import numpy as np

from .embedding_client import EXPECTED_DIM, EmbeddingClient

logger = logging.getLogger(__name__)

# DEFAULT model identity stamped into a scope. If the running embed server serves
# a different model, stored vectors are incomparable to new queries — the guard
# refuses to open such a scope. This is now the DEFAULT only — the store
# takes `embedding_model` / `embedding_dim` from config so a model swap restamps.
EMBEDDING_MODEL_ID = "snowflake-arctic-embed-l-v2.0"

# Metadata key holding the IDs of Codex entries this memory anchors (Phase 2).
# ChromaDB metadata values MUST be scalar (str/int/float/bool) — a list is
# REJECTED (verified empirically). So the list is stored JSON-ENCODED as a
# string under this key and decoded back to a list on query. The "anchor" of
# memory-anchored Codex lives here.
_CODEX_REFS_KEY = "codex_refs"

# The stable surrogate IDENTITY key. A memory's storage key is its
# SHA-256 content hash (Chroma primary key + dedup fingerprint), but that hash
# RE-KEYS on any text edit (edit_content delete-old-hash + add-new-hash). So a
# `gate_on` pointing at a content hash would DANGLE the instant A's text is
# edited — silent permanent suppression, no error. The `mem_uid` is minted ONCE
# at add(), stored in metadata, and NEVER changes on edit (edit_content carries
# metadata forward), so it survives the re-key. `gate_on` references the uid, not
# the hash. Natural-key → surrogate-key demotion (correct DB practice for a key
# that must outlive content edits).
_MEM_UID_KEY = "mem_uid"

# HNSW sync threshold. Chroma 1.4.1 defaults this to 1000 — "flush the
# vector index to disk after this many newly-added vectors". Our corpus is ~50×
# smaller (dozens/scope), so the default is NEVER tripped → the HNSW index never
# materializes to disk → a long-lived service that disturbs the un-synced segment
# raises "hnsw segment reader: Nothing found on disk" and recall silently dies
# until restart (a restart just replays the WAL into a fresh in-memory index).
# Lowering this catches ONGOING write bursts — but it is NOT sufficient on its
# own (proven live): sync_threshold is a ROLLING counter ("flush after N NEW
# writes since the last flush"), not a "keep <= N in the WAL" cap. A scope with
# fewer than N memories TOTAL (e.g. one holding 2) never accumulates N new writes,
# so it never crosses the threshold and stays WAL-only forever — the bug. The actual
# materialize-to-disk fix is force_flush_indexes() (pad-write-delete to cross the
# threshold on demand); this low value just keeps the index hot afterward.
# Verified live: settable at creation (configuration={"hnsw": {...}}) AND
# in place (col.modify(configuration={"hnsw": {"sync_threshold": N}})). Acceptance
# instrument: a VECTOR segment row in `max_seq_id` once the index syncs.
HNSW_SYNC_THRESHOLD = 32

# The HNSW config block stamped on every scope at creation. `space` lives here in
# 1.4.1's structured `configuration=` param; the legacy `hnsw:space` metadata key
# is kept in parallel below for back-compat with the existing model-stamp reads.
_HNSW_CONFIG = {"space": "cosine", "sync_threshold": HNSW_SYNC_THRESHOLD}


class ModelMismatchError(Exception):
    """A scope was built with a different embedding model than is now running."""

    pass


class IndexUnavailableError(Exception):
    """
    A vector query hit the un-synced-segment failure — Chroma raised
    "hnsw segment reader: Nothing found on disk" because the HNSW index never
    materialized to disk. Distinct type so the API layer can flip the index-health
    flag and log LOUD instead of letting recall degrade to a SILENT empty result.
    Carries the originating scope + raw message.
    """

    def __init__(self, scope: str, original: Exception):
        self.scope = scope
        self.original = original
        super().__init__(f"HNSW index unavailable for scope '{scope}': {original}")


# The signature substring Chroma 1.4.1 raises when the on-disk HNSW reader finds
# no materialized index (the never-synced-index bug). Matched case-insensitively.
_HNSW_UNAVAILABLE_SIG = "nothing found on disk"

# ── Migration temp naming (single source) ─────────────────────────────────────
# The temp-collection naming rule for reembed_all's atomic migration. ONE
# definition. The boot/shutdown janitor never derives a base scope back out of a
# temp name (the 512-char truncation could mangle it) — the manifest sidecar
# records both halves explicitly.
MIGRATION_TEMP_PREFIX = "mig-"


def migration_temp_name(scope: str) -> str:
    """Temp collection name for a scope mid-migration — distinct, valid
    (3-512, alnum-bounded), collision-gated by reembed_all before use."""
    return f"{MIGRATION_TEMP_PREFIX}{scope}"[:512]


class ExternalEmbeddingFunction(chromadb.EmbeddingFunction):
    """
    ChromaDB embedding function delegating to the external embed server via
    EmbeddingClient. Lifted verbatim from SpindL.
    """

    def __init__(self, client: EmbeddingClient):
        self._client = client

    def __call__(self, input: list[str]) -> list[np.ndarray]:
        vectors = self._client.embed_batch(input)
        return [np.array(v, dtype=np.float32) for v in vectors]

    def name(self) -> str:
        return "recall_stack_external_embedding"

    def get_config(self) -> dict:
        return {"base_url": self._client.base_url}

    @classmethod
    def build_from_config(cls, config: dict) -> "ExternalEmbeddingFunction":
        return cls(EmbeddingClient(base_url=config["base_url"]))


class MemoryStore:
    """Scope-based ChromaDB memory storage (cosine, model-guarded)."""

    def __init__(
        self,
        memory_dir: str,
        embedding_client: EmbeddingClient,
        embedding_model: str = EMBEDDING_MODEL_ID,
        embedding_dim: int = EXPECTED_DIM,
        uid_factory: Callable[[], str] | None = None,
    ):
        """
        Args:
            memory_dir: Root persist dir. Each scope is a Chroma collection
                inside this one PersistentClient.
            embedding_client: EmbeddingClient bridging the embed server.
            embedding_model: Model identity stamped into each scope + checked by the
                mixing guard (config.embed_model). Default = the arctic model.
            embedding_dim: Stamped into scope metadata (config.embed_dim). Default 1024.
            uid_factory: mints a memory's stable `mem_uid` at add().
                Default `uuid.uuid4().hex`. Injectable so tests can mint
                deterministic uids.
        """
        self._memory_dir = memory_dir
        self._embedding_fn = ExternalEmbeddingFunction(embedding_client)
        self._embedding_model = embedding_model
        self._embedding_dim = embedding_dim
        self._uid_factory = uid_factory or (lambda: uuid.uuid4().hex)
        # {mem_uid -> (scope, content_hash)} resolver. Chroma has no
        # metadata-field index, so uid→memory is a metadata scan; this caches it.
        # None = not yet built (lazy); a write invalidates it (set back to None)
        # so the next lookup rebuilds. Instant at this corpus size; an explicit
        # index is the documented scaling seam.
        self._uid_index: Optional[dict[str, tuple[str, str]]] = None
        logger.info(
            "Initializing MemoryStore at %s (metric=cosine, model=%s, dim=%d)",
            memory_dir, embedding_model, embedding_dim,
        )
        self._client = chromadb.PersistentClient(path=memory_dir)
        self._scopes: dict[str, "chromadb.Collection"] = {}
        # Per-scope enable flag lives in a JSON sidecar next to the
        # Chroma data, mirroring CodexStore's codex.json (NOT in Chroma collection
        # metadata — that path has a whole-dict-replace footgun on modify(), and a
        # sidecar hot-reloads on every read so a GUI toggle takes effect with NO
        # service restart). Shape: {"<scope>": {"enabled": bool}}. A scope absent
        # from the file defaults ENABLED, so existing scopes need no migration.
        self._scope_state_path = Path(memory_dir) / "scope_state.json"
        # Crashed-migration manifest (sidecar beside scope_state.json).
        # reembed_all writes its temp roster here BEFORE creating any temp; the
        # boot/shutdown janitor (reap_migration_temps) acts ONLY on listed names.
        self._migration_state_path = Path(memory_dir) / "migration_state.json"

    # ── Per-scope enable gate (sidecar, hot-reloaded) ─────────────────

    def _load_scope_state(self) -> dict:
        """Read scope_state.json fresh. Missing/corrupt → empty (all-enabled)."""
        if not self._scope_state_path.exists():
            return {}
        try:
            with open(self._scope_state_path, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.error(
                "Failed to read scope state (%s): %s — defaulting all-enabled",
                self._scope_state_path, e,
            )
            return {}
        return data if isinstance(data, dict) else {}

    def _save_scope_state(self, data: dict) -> None:
        self._scope_state_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._scope_state_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def is_scope_enabled(self, scope: str) -> bool:
        """
        Is this scope swept by recall? Default True for any scope not present in
        the sidecar (so existing scopes — and freshly created ones — are enabled
        without an explicit write). Only an explicit `enabled: false` gates it out.
        """
        entry = self._load_scope_state().get(scope)
        if not isinstance(entry, dict):
            return True
        return bool(entry.get("enabled", True))

    def set_scope_enabled(self, scope: str, enabled: bool) -> bool:
        """
        Flip a scope's enable flag. Returns True if the scope exists on disk
        (mirrors codex_store.set_index_enabled's contract). A toggle on a
        nonexistent scope returns False and writes nothing.
        """
        if scope not in self.list_scopes():
            return False
        data = self._load_scope_state()
        data.setdefault(scope, {})["enabled"] = enabled
        self._save_scope_state(data)
        return True

    def enabled_scopes(self) -> list[str]:
        """
        The recall allow-list: every scope on disk that isn't toggled off. The
        ONE definition the recall / force / probe sweep sites share (this
        replaced the hand-typed config.scopes list).
        """
        return [s for s in self.list_scopes() if self.is_scope_enabled(s)]

    # ── Scope management ──────────────────────────────────────────────

    def open_scope(self, scope: str) -> "chromadb.Collection":
        """
        Open (or create) a scope's collection, enforcing the model guard.

        On create: stamps the embedding model + dim into collection metadata.
        On open: refuses (ModelMismatchError) if the stamped model differs from
        the one we're running — incomparable vectors are a silent-corruption
        risk, so we fail loud.
        """
        if scope in self._scopes:
            return self._scopes[scope]

        # Validate BEFORE touching Chroma. This is the chokepoint every read/write
        # path funnels through (browse, seed, move, recall), so validating here —
        # not just in create_scope — closes the hole where a bad name (e.g. one
        # with spaces) reaches get_or_create_collection raw and 500s. Safe to
        # validate unconditionally: Chroma enforces the same rules at creation, so
        # no invalid-named scope can already exist on disk to be locked out.
        self._validate_scope_name(scope)

        col = self._client.get_or_create_collection(
            name=scope,
            embedding_function=self._embedding_fn,
            # Stamp the low sync_threshold at creation so the HNSW index
            # actually persists to disk at our corpus scale. Only affects NEW
            # scopes; existing ones are flipped down by resync_existing_scopes().
            configuration={"hnsw": dict(_HNSW_CONFIG)},
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": self._embedding_model,
                "embedding_dim": self._embedding_dim,
            },
        )

        # Guard: an existing collection may have been built with another model.
        stamped_model = (col.metadata or {}).get("embedding_model")
        if stamped_model and stamped_model != self._embedding_model:
            raise ModelMismatchError(
                f"Scope '{scope}' was built with embedding model "
                f"'{stamped_model}', but the server is running "
                f"'{self._embedding_model}'. Vectors are incomparable — re-embed "
                f"the scope or point at the matching model."
            )

        self._scopes[scope] = col
        return col

    # ── HNSW sync-threshold maintenance ───────────────────────────────

    def resync_existing_scopes(self) -> dict:
        """
        Flip every existing scope's stored `sync_threshold` down to
        HNSW_SYNC_THRESHOLD (in place, via col.modify) if it's currently higher.

        Existing scopes were created under Chroma's default 1000 (stamped into
        their persisted config), so the create-time fix in open_scope does NOT
        reach them — only NEW scopes. This brings the live corpus off 1000 with
        no re-embed: modify() rewrites the config block, the vectors are
        untouched (verified live — the UpdateHNSWConfiguration path carries
        sync_threshold and persists it).

        Idempotent: a scope already at/below the target is skipped, so this is
        safe to call on every boot. Returns {scope: old_threshold} for the ones
        actually changed (empty dict once the corpus is converged).

        Per-scope failures are logged and skipped, not raised — one stubborn
        scope must not abort the whole boot-time sweep.
        """
        changed: dict[str, int] = {}
        for scope in self.list_scopes():
            try:
                col = self._client.get_collection(name=scope)
                current = ((col.configuration or {}).get("hnsw") or {}).get(
                    "sync_threshold"
                )
                if current is None or current <= HNSW_SYNC_THRESHOLD:
                    continue
                col.modify(
                    configuration={"hnsw": {"sync_threshold": HNSW_SYNC_THRESHOLD}}
                )
                changed[scope] = current
                logger.info(
                    "HNSW resync: scope '%s' sync_threshold %d -> %d",
                    scope, current, HNSW_SYNC_THRESHOLD,
                )
            except Exception as e:
                logger.warning(
                    "HNSW resync: could not modify scope '%s': %s", scope, e
                )
        if changed:
            # Drop cached handles so the next open_scope rebinds against the
            # modified config (the in-process handle predates the modify()).
            self._scopes.clear()
        return changed

    def _vector_segment_synced(self, scope: str) -> bool:
        """Has this scope's VECTOR (HNSW) segment been materialized to disk? True
        iff its segment id has a max_seq_id row — the acceptance instrument.
        Read directly from chroma.sqlite3 (Chroma exposes no API for this)."""
        import sqlite3

        db = Path(self._memory_dir) / "chroma.sqlite3"
        if not db.exists():
            return False
        try:
            con = sqlite3.connect(str(db))
            # the scope's VECTOR segment id
            row = con.execute(
                "SELECT s.id FROM segments s "
                "JOIN collections c ON c.id = s.collection "
                "WHERE c.name = ? AND s.scope = 'VECTOR'",
                (scope,),
            ).fetchone()
            if not row:
                con.close()
                return False
            seg_id = row[0]
            synced = con.execute(
                "SELECT 1 FROM max_seq_id WHERE segment_id = ?", (seg_id,)
            ).fetchone()
            con.close()
            return synced is not None
        except Exception as e:
            logger.warning("HNSW: could not read sync state for '%s': %s", scope, e)
            return False

    def force_flush_indexes(self) -> dict:
        """
        Force every un-synced scope's HNSW index to materialize to disk — the
        ACTUAL fix for the never-syncs bug.

        Why a low sync_threshold isn't enough (proven live): sync_threshold is a
        ROLLING counter — "flush after N NEW writes accumulate since the last
        flush", not "keep <= N in the WAL". A scope with fewer than N memories
        TOTAL (e.g. one holding 2) never accumulates N new writes, so it never
        crosses the threshold and never flushes — the index stays WAL-only
        forever, which IS the bug. No explicit flush primitive exists in the
        chroma 1.4.1 Python API (verified: no compact/flush/persist on client,
        server, bindings, or collection).

        The mechanism: write `sync_threshold` ephemeral dummy vectors then delete
        them. Crossing the threshold triggers the flush, which materializes
        EVERYTHING in the WAL — including the real memories — to disk. Deleting
        the dummies afterward leaves the real memories synced on disk (proven
        live: the real docs survive, VECTOR stays in max_seq_id). One-time cost
        per un-synced scope; converged scopes are skipped (no embed cost).

        Best-effort + per-scope isolated. Returns {scope: "flushed" | "already" |
        "error: ..."}.
        """
        out: dict[str, str] = {}
        for scope in self.list_scopes():
            # Boot path: skip a scope already on disk (cheap-start). NOTE this is a
            # COARSE check — `max_seq_id` having a row means the segment synced at
            # SOME point, not that it's CURRENT (proven live: a +1 runtime add
            # leaves the row's seq_id STALE). The boot skip is fine because boot
            # runs once from a cold WAL; the per-write path (flush_scope) must NOT
            # trust this flag, and doesn't.
            if self._vector_segment_synced(scope):
                out[scope] = "already"
                continue
            out[scope] = self.flush_scope(scope)
        return out

    def flush_scope(self, scope: str) -> str:
        """
        Force ONE scope's HNSW index to materialize to disk, UNCONDITIONALLY — the
        per-curation-write fix.

        Why unconditional: after a runtime add the scope's `max_seq_id` row still
        exists from a PRIOR flush but its seq_id is STALE — the new vector sits
        WAL-only, exactly the bug's window, just smaller (proven live: the row
        stays at seq_id 19 across a +1 add; only a fresh flush advances it to 36).
        So a "skip if synced" check would wrongly skip the scope that most needs
        flushing. This always pads-and-deletes.

        Called at the END of every curation write path (/seed, /memory/edit,
        /memory/move) so a GUI add/edit is on disk before the next read can hit a
        stale segment. Cost: HNSW_SYNC_THRESHOLD throwaway embeds per write (a
        fraction of a second; only the user-initiated curation path, never recall).

        Returns "flushed" | "empty" | "error: ...". Best-effort: a flush failure is
        logged but never raised — the write itself already succeeded; a failed
        flush just leaves the pre-existing (boot) sync in place, no worse than
        before this method existed.
        """
        try:
            col = self.open_scope(scope)
            if col.count() == 0:
                return "empty"
            pad_ids = [f"__hnsw_flush_pad_{i}__" for i in range(HNSW_SYNC_THRESHOLD)]
            col.add(
                ids=pad_ids,
                documents=[f"hnsw flush pad {i}" for i in range(HNSW_SYNC_THRESHOLD)],
            )
            col.delete(ids=pad_ids)
            self._uid_index = None  # pads touched the collection
            logger.debug("flush_scope('%s') -> flushed", scope)
            return "flushed"
        except Exception as e:
            logger.warning("flush_scope('%s') failed: %s", scope, e)
            return f"error: {e}"

    def reap_orphan_segment_dirs(self) -> list[str]:
        """
        Delete UUID-named segment directories under memory_dir that no live
        segment in chroma.sqlite3 references — the residue of deleted /
        re-embedded / renamed collections (Chroma 1.4.1 drops the SQLite rows on
        delete_collection but, on Windows, does NOT reap the on-disk dir, an
        open-handle artefact). Harmless to recall (only live segments are read),
        pure disk hygiene.

        SAFE BY CONSTRUCTION: a dir is reaped ONLY if its name is absent from the
        live `segments.id` set — the exact check used to identify the orphans in
        the first place. A best-effort delete; a dir Chroma still holds open (WinError 32)
        is logged and left for the next boot. Returns the names actually removed.
        """
        import shutil
        import sqlite3

        mem_dir = Path(self._memory_dir)
        db = mem_dir / "chroma.sqlite3"
        if not db.exists():
            return []
        try:
            con = sqlite3.connect(str(db))
            live = {row[0] for row in con.execute("SELECT id FROM segments")}
            con.close()
        except Exception as e:
            logger.warning("segment reap: could not read segment ids: %s", e)
            return []

        reaped: list[str] = []
        for child in mem_dir.iterdir():
            if not child.is_dir():
                continue
            # Segment dirs are named by UUID; skip anything that's a live segment.
            if child.name in live:
                continue
            # Defensive: only touch UUID-shaped names (don't nuke a stray real dir).
            try:
                uuid.UUID(child.name)
            except ValueError:
                continue
            try:
                shutil.rmtree(child)
                reaped.append(child.name)
            except Exception as e:
                logger.warning(
                    "segment reap: could not remove orphan '%s' (held open?): %s",
                    child.name, e,
                )
        if reaped:
            logger.info("segment reap: removed %d orphan segment dir(s)", len(reaped))
        return reaped

    def add(
        self,
        scope: str,
        content: str,
        metadata: Optional[dict] = None,
        occurred: Optional[str] = None,
        codex_refs: Optional[list[str]] = None,
    ) -> str:
        """
        Add a memory to a scope. ID is the SHA-256 content hash (stable; exact
        duplicates collapse to the same ID). Returns the doc ID.

        Two distinct timestamps (by design):
          - `timestamp` (write-time): auto-stamped, always present, bookkeeping
            only — NOT shown in the injection. "when I stored this."
          - `occurred` (event-time): OPTIONAL — the date the thing actually
            happened. This is what the injection displays. Omit it when the
            event-date is genuinely unknown ("hazy on when it occurred"); the
            formatter then renders `[date unknown]` rather than a wrong date.
            Conflating the two would show the store-date as if it were the
            event-date (a February event entered in June reading as June) — a
            silent misrepresentation.

        codex_refs (Phase 2, OPTIONAL): IDs of Codex entries this prose memory
        anchors. Stored JSON-ENCODED (Chroma rejects list metadata). Empty/None
        for ordinary prose memories — most memories anchor nothing.

        A stable surrogate `mem_uid` is minted ONCE here and stored in
        metadata. The RETURN VALUE is still the content-hash doc_id (the public
        addressing key every CRUD/force caller uses) — the uid is IDENTITY, not the
        addressing key, and is read via `uid_for()` / `resolve_uid()`. Re-adding
        identical content returns the existing memory's content-hash AND keeps its
        existing uid (no second uid for the same content).
        """
        col = self.open_scope(scope)
        doc_id = self._content_id(content)

        meta = metadata.copy() if metadata else {}
        meta.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        meta.setdefault("enabled", True)  # per-memory recall toggle (Gate; Phase 4 UI)
        if occurred:
            meta["occurred"] = occurred  # event-date; absence is meaningful (unknown)
        if codex_refs:
            # JSON-encode: Chroma forbids list-valued metadata (verified).
            meta[_CODEX_REFS_KEY] = json.dumps(codex_refs)

        # Exact-duplicate short-circuit (content-hash ID). The memory already
        # exists → return its content-hash. Its uid is untouched (re-adding the
        # same content must NOT mint a second identity for it).
        existing = col.get(ids=[doc_id], include=[])
        if existing["ids"]:
            return doc_id

        # Mint the stable surrogate identity ONCE, here, at creation.
        # A caller-supplied mem_uid (e.g. a migration carrying identity forward,
        # or a test pinning a deterministic uid) is honored; else mint fresh.
        # This is the ONLY birthplace of a uid.
        meta.setdefault(_MEM_UID_KEY, self._uid_factory())

        # Referential integrity: a gate_on supplied at creation must point
        # at a live uid, must not self-gate, must not close a cycle. Raises
        # ValueError (→ HTTP 400) BEFORE anything is written.
        gate_on = meta.get("gate_on")
        if gate_on:
            self._validate_gate_on(gate_on, self_uid=meta[_MEM_UID_KEY])

        # A relevance_floor supplied at creation gets the same write-time
        # validation as the meta-edit path (the store is the chokepoint).
        # 0/None normalizes to "no floor" (the max() identity — the clear rule).
        if "relevance_floor" in meta:
            meta["relevance_floor"] = self._validate_floor(meta["relevance_floor"])

        col.add(ids=[doc_id], documents=[content], metadatas=[meta])
        self._uid_index = None  # invalidate the resolver cache (a uid was born)
        return doc_id

    def query(
        self, scope: str, query_text: str, top_k: int = 5
    ) -> list[dict]:
        """
        Semantic query within one scope. Returns dicts with
        {id, content, scope, distance, metadata}, nearest-first.

        Honors the per-memory `enabled` flag (disabled memories never ship).
        Cosine distance: 0 = identical, up to 2 = opposite (typically [0,1] for
        normalized embeds of related text).
        """
        col = self.open_scope(scope)
        count = col.count()
        if count == 0:
            return []

        res = col.query(query_texts=[query_text], n_results=min(top_k, count))
        out = []
        ids = res["ids"][0]
        for i, doc_id in enumerate(ids):
            meta = res["metadatas"][0][i] or {}
            if not meta.get("enabled", True):
                continue  # per-memory toggle enforced AT RECALL, not just stored
            meta = self._decode_codex_refs(meta)
            out.append(
                {
                    "id": doc_id,
                    "content": res["documents"][0][i],
                    "scope": scope,
                    "distance": res["distances"][0][i],
                    "metadata": meta,
                }
            )
        return out

    @staticmethod
    def _decode_codex_refs(meta: dict) -> dict:
        """
        Decode the JSON-encoded `codex_refs` string back into a list so callers
        (recall.py) get a clean list[str]. Malformed JSON degrades to no refs —
        a corrupt anchor must never break recall. Returns a shallow copy.
        """
        raw = meta.get(_CODEX_REFS_KEY)
        if raw is None:
            return meta
        out = dict(meta)
        try:
            decoded = json.loads(raw)
            out[_CODEX_REFS_KEY] = decoded if isinstance(decoded, list) else []
        except (json.JSONDecodeError, TypeError):
            logger.warning("memory %s has malformed codex_refs: %r", meta.get("timestamp"), raw)
            out[_CODEX_REFS_KEY] = []
        return out

    def get_by_ids(self, scopes: list[str], ids: list[str]) -> list[dict]:
        """
        Fetch memories by exact ID across scopes, BYPASSING the semantic query and
        the per-memory `enabled` flag. For the Phase-3.5 force path: the user
        explicitly named these, so they ship regardless of relevance OR toggle.

        Returns the same dict shape as query() (minus `distance` → set to 0.0,
        an exact/forced hit). Missing IDs are silently skipped. Order follows the
        input `ids` (so the force command's order is preserved).
        """
        found: dict[str, dict] = {}
        for scope in scopes:
            col = self.open_scope(scope)
            try:
                res = col.get(ids=ids, include=["documents", "metadatas"])
            except Exception as e:
                logger.warning("force get_by_ids failed in scope %s: %s", scope, e)
                continue
            for i, doc_id in enumerate(res["ids"]):
                if doc_id in found:
                    continue  # first scope wins
                meta = self._decode_codex_refs(res["metadatas"][i] or {})
                found[doc_id] = {
                    "id": doc_id,
                    "content": res["documents"][i],
                    "scope": scope,
                    "distance": 0.0,  # forced — exact, not a search hit
                    "metadata": meta,
                }
        return [found[i] for i in ids if i in found]

    def query_scopes(
        self, scopes: list[str], query_text: str, top_k: int = 5
    ) -> list[dict]:
        """
        Query several scopes and merge, nearest-first across all of them.
        top_k is applied per-scope; the caller trims the merged set.
        """
        merged: list[dict] = []
        for scope in scopes:
            try:
                merged.extend(self.query(scope, query_text, top_k=top_k))
            except Exception as e:
                # Translate the un-synced-segment failure into a distinct
                # type so the caller surfaces it LOUD (not a silent empty recall).
                # Any other error propagates unchanged to recall's graceful-degrade.
                if _HNSW_UNAVAILABLE_SIG in str(e).lower():
                    raise IndexUnavailableError(scope, e) from e
                raise
        merged.sort(key=lambda r: r["distance"])
        return merged

    def list_scopes(self) -> list[str]:
        """All scope (collection) names that exist on disk."""
        return [c.name for c in self._client.list_collections()]

    def create_scope(self, scope: str) -> bool:
        """
        Create an EMPTY scope (collection) explicitly — for the Phase-4 UI's
        "+ New scope" path, so a scope taxonomy (project-notes / reference / …) can
        be pre-built before any memory is added. Empty collections persist + list
        across restarts (verified), so this is durable, not ephemeral.

        Returns True if newly created, False if the scope already existed. Raises
        ValueError on an invalid name (validated inside open_scope) so the API can
        surface a clean message instead of a raw Chroma exception.
        """
        existed = scope in self.list_scopes()
        self.open_scope(scope)  # validates + get_or_create materializes it on disk
        return not existed

    def delete_scope(self, scope: str) -> bool:
        """
        Delete a scope and EVERYTHING in it (the `rm -rf`). Chroma's
        delete_collection drops the collection + all its vectors in one call —
        irreversible, no undo (the UI gates this with type-to-confirm; the backend
        is a clean primitive). Also evicts the cached Collection handle so a later
        open_scope re-materializes a fresh (empty) one if the name is reused.

        Returns True if the scope existed and was dropped, False if it was absent
        (a no-op delete is not an error — idempotent).
        """
        if scope not in self.list_scopes():
            return False
        self._client.delete_collection(name=scope)
        self._scopes.pop(scope, None)  # invalidate the handle cache
        self._uid_index = None  # the scope's uids left the corpus
        # Drop any enable-state for the gone scope so a later same-named
        # scope doesn't inherit a stale toggle.
        state = self._load_scope_state()
        if scope in state:
            del state[scope]
            self._save_scope_state(state)
        return True

    def rename_scope(self, old: str, new: str) -> bool:
        """
        Rename a scope IN PLACE via Chroma's collection.modify(name=) — vectors are
        preserved, NO re-embed (confirmed on chroma 1.4.1). A pure relabel:

          - `new` is validated (same rule as create); invalid → ValueError.
          - REJECT on collision: if `new` already exists, raise ValueError ("name
            taken"). Rename never silently merges two scopes (deliberate decision).
          - `old` absent → return False (nothing to rename).
          - old == new → no-op True.

        Evicts BOTH cache entries (old handle is stale; new will be re-opened).
        """
        if old == new:
            return True
        self._validate_scope_name(new)
        existing = self.list_scopes()
        if old not in existing:
            return False
        if new in existing:
            raise ValueError(f"scope '{new}' already exists — rename would merge; rejected")
        col = self.open_scope(old)
        col.modify(name=new)
        # The cached handle under `old` now points at a renamed collection; drop
        # both keys so the next open_scope rebinds cleanly under the new name.
        self._scopes.pop(old, None)
        self._scopes.pop(new, None)
        self._uid_index = None  # uids in this scope now resolve under the new name
        # Carry enable-state across the rename (a disabled scope stays
        # disabled under its new name; clear the old key).
        state = self._load_scope_state()
        if old in state:
            state[new] = state.pop(old)
            self._save_scope_state(state)
        return True

    @staticmethod
    def _validate_scope_name(scope: str) -> None:
        """
        Enforce Chroma's collection-name rules up front (a scope name IS a Chroma
        collection name + a dir name): 3–512 chars, start/end alphanumeric, only
        [a-zA-Z0-9._-] between, no consecutive dots. Raise ValueError with a
        human message on violation. (Lifting Chroma's rules here means the UI gets
        a clear error, not a 500 from deep in chromadb.)
        """
        import re

        if not (3 <= len(scope) <= 512):
            raise ValueError("scope name must be 3–512 characters")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*[a-zA-Z0-9]", scope):
            raise ValueError(
                "scope name must start/end alphanumeric and contain only "
                "letters, digits, '.', '_', '-'"
            )
        if ".." in scope:
            raise ValueError("scope name must not contain '..'")

    def count(self, scope: str) -> int:
        return self.open_scope(scope).count()

    def corpus_stats(self) -> dict:
        """
        Summarize the on-disk corpus for the Connection-tab confirm gate:
        {scopes: int, memories: int, populated: int}. `populated` = scopes with
        at least one memory — the ones a model swap would orphan / re-embed.

        Counts EVERY scope on disk (list_scopes), not just config.scopes — a model
        swap touches the whole persisted corpus, not only the currently-enabled
        recall set.
        """
        names = self.list_scopes()
        per = {n: self.count(n) for n in names}
        return {
            "scopes": len(names),
            "memories": sum(per.values()),
            "populated": sum(1 for c in per.values() if c > 0),
        }

    # ── Model migration (Connection-tab re-embed) ─────────────────────

    def _load_migration_manifest(self) -> Optional[dict]:
        """Read migration_state.json fresh. Missing → None (no crashed migration
        — the overwhelmingly common case, so boot/shutdown pay one stat() only).
        Corrupt → None + LOUD log: the janitor must never guess at temp names."""
        if not self._migration_state_path.exists():
            return None
        try:
            with open(self._migration_state_path, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.error(
                "migration manifest unreadable (%s): %s — janitor will "
                "not touch any collection this pass",
                self._migration_state_path, e,
            )
            return None
        if not isinstance(data, dict) or not isinstance(data.get("temps"), list):
            logger.error("migration manifest malformed — ignoring it")
            return None
        return data

    def _write_migration_manifest(self, roster: list[dict], phase: str) -> None:
        """Persist the in-flight migration's temp roster — written BEFORE any temp
        collection exists (phase='embed') and again at the point of no return
        (phase='commit'). This is what makes a hard-killed migration recoverable:
        the worker is a daemon thread with no finally, so the manifest on disk is
        the only witness a crash leaves behind."""
        self._migration_state_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._migration_state_path, "w", encoding="utf-8") as f:
            json.dump({"phase": phase, "temps": roster}, f, indent=2, ensure_ascii=False)

    def _clear_migration_manifest(self) -> None:
        try:
            self._migration_state_path.unlink(missing_ok=True)
        except OSError as e:
            logger.warning("could not remove migration manifest: %s", e)

    def reap_migration_temps(self) -> dict:
        """
        Clean up after a HARD-KILLED migration (the re-embed worker is a
        daemon thread — Ctrl-C / kill / power loss mid-migration ends it with no
        cleanup). Runs at boot (load-bearing — it's the only path that survives a
        kill -9) and at graceful shutdown (courtesy fast-path).

        Reads the manifest reembed_all wrote before creating any temp, then for
        each listed temp still on disk:
          - real scope EXISTS  → pre-commit crash; the original is intact and the
            temp may be PARTIAL → drop the temp ("reaped").
          - real scope MISSING → mid-commit crash; the temp is a COMPLETE copy on
            the migration's target model and the ONLY copy of that scope's data →
            finish the interrupted rename ("recovered" — the deliberate policy). The
            recovered scope is stamped with the NEW model while config still
            points at the old one, so the model-mismatch guard yells until the
            Connection tab is re-pointed — loud and explicit, data safe.

        Collections NOT in the manifest are NEVER touched, whatever their name —
        a real scope a user happened to call "mig-velvet" is not ours to delete;
        it's surfaced in "unclaimed" for the log/health line only. No manifest →
        pure no-op. Per-temp errors leave the manifest in place so the next boot
        retries. Returns {reaped, recovered, unclaimed, errors}.
        """
        out: dict = {"reaped": [], "recovered": [], "unclaimed": [], "errors": {}}
        names = set(self.list_scopes())
        manifest = self._load_migration_manifest()
        claimed = {t.get("temp") for t in manifest["temps"]} if manifest else set()
        out["unclaimed"] = sorted(
            n for n in names
            if n.startswith(MIGRATION_TEMP_PREFIX) and n not in claimed
        )
        if manifest is None:
            return out
        logger.warning(
            "interrupted migration detected (phase=%s, %d temp(s) "
            "listed) — janitor running",
            manifest.get("phase"), len(manifest["temps"]),
        )
        for entry in manifest["temps"]:
            temp, scope = entry.get("temp"), entry.get("scope")
            if not temp or not scope or temp not in names:
                continue  # never created, or already cleaned
            try:
                if scope in names:
                    self._client.delete_collection(name=temp)
                    out["reaped"].append(temp)
                else:
                    self._client.get_collection(name=temp).modify(name=scope)
                    out["recovered"].append(scope)
                    logger.warning(
                        "recovered scope '%s' from orphan temp '%s' — "
                        "it is embedded on the migration's TARGET model; re-point "
                        "the embed config if recall reports a model mismatch",
                        scope, temp,
                    )
                self._scopes.pop(temp, None)
            except Exception as e:  # noqa: BLE001 — best-effort, per-temp isolated
                logger.warning("migration janitor failed on temp '%s': %s", temp, e)
                out["errors"][temp] = str(e)
        if out["recovered"]:
            self._uid_index = None  # collections changed names under the cache
        if out["errors"]:
            logger.warning("migration manifest kept for retry next boot (errors above)")
        else:
            self._clear_migration_manifest()
        return out

    def reembed_all(
        self,
        new_client: "EmbeddingClient",
        new_model: str,
        new_dim: int,
        *,
        progress=None,
    ) -> dict:
        """
        Re-embed the ENTIRE on-disk corpus onto a new embedding model, ATOMICALLY.

        This is the Connection-tab "swap to a different model" migration. The text
        of every memory is preserved (Chroma stores the document); only the VECTORS
        change. Codex `codex_refs` are plain ID strings in metadata — they ride along
        untouched, so the anchor→Codex links survive the swap automatically (an
        anchor memory is re-embedded like any other; its pointer is byte-identical).

        ALL-OR-NOTHING (the chosen design): each scope is re-embedded
        into a FRESH temp collection (built with `new_client`'s embedding function,
        which calls the new endpoint). Only after EVERY scope migrates clean are the
        originals dropped and the temps renamed into place. If the new endpoint fails
        partway (network drop / rate-limit / timeout → EmbeddingError), every temp is
        torn down and the ORIGINAL corpus is left 100% intact on the old model. No
        mixed-model corpus can ever exist.

        Mutates this store IN PLACE on success: the embedding function, stamped
        model, and dim are swapped to the new ones, and the handle cache is cleared
        so subsequent opens use the new function. (The caller also rebuilds the
        module-level client/store references; this keeps THIS instance coherent too.)

        Args:
            new_client: an EmbeddingClient already pointed at the new endpoint
                (the caller has probed it ready before calling).
            new_model / new_dim: the identity to stamp into the migrated scopes.
            progress: optional callable(done:int, total:int, scope:str) for UI.

        Returns {migrated: int, memories: int} on success.
        Raises EmbeddingError (propagated) if the new endpoint fails mid-migration —
        after fully rolling back the temp collections.
        """
        new_fn = ExternalEmbeddingFunction(new_client)
        scopes = self.list_scopes()
        total = sum(self.count(s) for s in scopes)

        # temp name per scope — module-level single source (the janitor
        # shares this rule via the manifest, never re-derives it).
        _temp = migration_temp_name

        # SAFETY GATE (before touching anything): if a temp name collides with a
        # REAL existing scope (e.g. a user scope literally named "mig-notes"), the
        # stale-temp cleanup below would delete real data and the commit rename
        # would collide. Refuse the whole migration loudly rather than risk it.
        existing = set(scopes)
        collisions = [s for s in scopes if _temp(s) in existing]
        if collisions:
            raise ValueError(
                "cannot migrate: temp name(s) collide with real scopes "
                f"{['mig-' + c for c in collisions]} — rename those scopes first"
            )

        # Persist the temp roster BEFORE any temp exists. The worker is
        # a daemon thread (no finally on a hard kill), so this manifest is the
        # only witness a crash leaves for the boot janitor. Cleared on success
        # and after a clean rollback.
        roster = [{"temp": _temp(s), "scope": s} for s in scopes]
        self._write_migration_manifest(roster, phase="embed")

        created_temps: list[str] = []
        done = 0
        try:
            for scope in scopes:
                src = self.open_scope(scope)
                rows = src.get(include=["documents", "metadatas"])
                temp_name = _temp(scope)
                # A stale temp from a PRIOR crashed migration (mig-* not in the real
                # scope set — the collision gate above proved no real scope owns this
                # name) is safe to clear.
                if temp_name in self.list_scopes():
                    self._client.delete_collection(name=temp_name)
                temp = self._client.create_collection(
                    name=temp_name,
                    embedding_function=new_fn,
                    # A re-embed recreates the scope, so stamp the low
                    # sync_threshold here too — otherwise a re-embedded scope would
                    # silently revert to the 1000 default and re-acquire the bug.
                    configuration={"hnsw": dict(_HNSW_CONFIG)},
                    metadata={
                        "hnsw:space": "cosine",
                        "embedding_model": new_model,
                        "embedding_dim": new_dim,
                    },
                )
                created_temps.append(temp_name)

                ids = rows["ids"]
                if ids:
                    # add() triggers the NEW embedding function → embeds against the
                    # new endpoint. An endpoint failure raises EmbeddingError here.
                    temp.add(
                        ids=ids,
                        documents=rows["documents"],
                        metadatas=[m or {} for m in rows["metadatas"]],
                    )
                done += len(ids)
                if progress:
                    progress(done, total, scope)

            # All scopes re-embedded clean. Commit: drop originals, rename temps in.
            # Flag the point of no return first — past here every temp is
            # COMPLETE, so a crash leaves the janitor renaming temps in (recovery),
            # not dropping them. (The janitor's exists/missing rule is what decides;
            # the phase is forensics for its log line.)
            self._write_migration_manifest(roster, phase="commit")
            for scope in scopes:
                self._client.delete_collection(name=scope)
                self._scopes.pop(scope, None)
            for scope in scopes:
                temp = self._client.get_collection(name=_temp(scope))
                temp.modify(name=scope)
                self._scopes.pop(_temp(scope), None)
        except Exception:
            # Roll back EVERY temp; originals were never touched (delete happens only
            # in the commit block AFTER all re-embeds succeeded). Leave the corpus
            # exactly as it was on the old model.
            rollback_clean = True
            for temp_name in created_temps:
                try:
                    if temp_name in self.list_scopes():
                        self._client.delete_collection(name=temp_name)
                except Exception as e:
                    rollback_clean = False
                    logger.warning("rollback: could not drop temp %s: %s", temp_name, e)
                self._scopes.pop(temp_name, None)
            # A clean rollback leaves nothing for the janitor — clear the
            # manifest. A dirty one keeps it so the next boot retries the cleanup.
            if rollback_clean:
                self._clear_migration_manifest()
            raise

        # Success — the commit completed; nothing left for the janitor.
        self._clear_migration_manifest()

        # Swap THIS store's identity over so it stays coherent.
        self._embedding_fn = new_fn
        self._embedding_model = new_model
        self._embedding_dim = new_dim
        self._scopes.clear()
        self._uid_index = None  # collections were dropped + recreated under temp names
        logger.info("reembed_all: migrated %d scopes / %d memories to %s",
                    len(scopes), total, new_model)
        return {"migrated": len(scopes), "memories": total}

    # ── CRUD (Phase-4 UI curation surface) ────────────────────────────

    def list_all(self, scope: str) -> list[dict]:
        """
        Return EVERY memory in a scope (no query, no relevance, INCLUDING
        disabled ones) for the Phase-4 browse view. Disabled memories must be
        visible in the UI so they can be re-enabled — unlike query(), which
        filters them. `distance` is omitted (no query ran). Sorted by
        `occurred` then `timestamp` (newest-ish first is a UI nicety, not a
        contract).
        """
        col = self.open_scope(scope)
        if col.count() == 0:
            return []
        res = col.get(include=["documents", "metadatas"])
        out = []
        for i, doc_id in enumerate(res["ids"]):
            meta = self._decode_codex_refs(res["metadatas"][i] or {})
            out.append(
                {
                    "id": doc_id,
                    "content": res["documents"][i],
                    "scope": scope,
                    "metadata": meta,
                }
            )
        out.sort(
            key=lambda r: (
                r["metadata"].get("occurred", ""),
                r["metadata"].get("timestamp", ""),
            ),
            reverse=True,
        )
        return out

    def gate_target_uids(self) -> set[str]:
        """
        Every uid currently referenced by SOME memory's `gate_on` — i.e. the set of
        gate-memories A that, if they ship, open a window (and so get flatten-held).
        A full metadata scan (no Chroma metadata index); instant at this corpus,
        and recall reads it once per turn. The scaling seam is the same in-memory
        index as the uid resolver.
        """
        targets: set[str] = set()
        for scope in self.list_scopes():
            col = self.open_scope(scope)
            if col.count() == 0:
                continue
            res = col.get(include=["metadatas"])
            for meta in res["metadatas"]:
                go = (meta or {}).get("gate_on")
                if isinstance(go, str) and go:
                    targets.add(go)
        return targets

    def referencing_gates(self, uid: str) -> list[str]:
        """
        The uids of every memory whose `gate_on` points at `uid` (the inbound gate
        edges). Used for the ON-DELETE policy: deleting a gate-target A
        leaves these B's gates DANGLING, so the delete must surface them, never let
        them rot silently. Empty list = A gates nobody → safe to drop quietly.
        """
        out: list[str] = []
        for b_uid, (scope, content_hash) in self._uid_map().items():
            if b_uid == uid:
                continue
            col = self.open_scope(scope)
            got = col.get(ids=[content_hash], include=["metadatas"])
            if not got["ids"]:
                continue
            if (got["metadatas"][0] or {}).get("gate_on") == uid:
                out.append(b_uid)
        return out

    def max_window_for_target(self, a_uid: str, default_window: int) -> int:
        """
        The longest resolved window (`gate_window` override, else `default_window`)
        among all memories B that gate on A (`a_uid`). This is how long A's FLATTEN
        hold must last when A ships: until NO dependent B could still be in-window,
        i.e. A_turn + this value (X+Y for the widest-windowed dependent). With one
        B it's just B's window; with several, the max — and the max is taken over
        the DEPENDENTS ONLY (seeding the max with the
        global default meant an override BELOW it could never shorten A's hold —
        A sat airtight-0 past its own window_end; caught live twice). Returns
        `default_window` only if A gates nobody (a benign hold length — A wouldn't
        be held in that case anyway).
        """
        widest: int | None = None
        for b_uid, (scope, content_hash) in self._uid_map().items():
            col = self.open_scope(scope)
            got = col.get(ids=[content_hash], include=["metadatas"])
            if not got["ids"]:
                continue
            meta = got["metadatas"][0] or {}
            if meta.get("gate_on") != a_uid:
                continue
            w = meta.get("gate_window")
            try:
                resolved = int(w) if w is not None else default_window
            except (TypeError, ValueError):
                resolved = default_window
            widest = resolved if widest is None else max(widest, resolved)
        return default_window if widest is None else widest

    def delete(self, scope: str, doc_id: str) -> bool:
        """
        Delete a memory by ID. Returns True if it existed, False otherwise.
        Idempotent — deleting a missing ID is a no-op that returns False.

        ON-DELETE policy (surface-as-dangling, NOT block): if the deleted
        memory is a gate-TARGET (some B's gate_on points at its uid), those B gates
        now dangle — their windows will never open again. We do NOT block the delete
        (the operator must be able to delete their own memory — blocking would be
        hostile), but we WARN loudly with the orphaned uids so it is never silent. The
        recall path independently surfaces the closed window (the suppression notice),
        and /gates shows the dangling reference — two more explicit signals downstream.
        """
        col = self.open_scope(scope)
        got = col.get(ids=[doc_id], include=["metadatas"])
        if not got["ids"]:
            return False
        deleted_uid = (got["metadatas"][0] or {}).get(_MEM_UID_KEY)
        orphaned = self.referencing_gates(deleted_uid) if deleted_uid else []
        col.delete(ids=[doc_id])
        self._uid_index = None  # a uid may have left the corpus
        if orphaned:
            logger.warning(
                "deleted gate-target memory (uid %s) still referenced by gate_on of "
                "%d memory(ies) %s — their gates now DANGLE (windows will not open). "
                "Clear or repoint their gate_on.",
                deleted_uid, len(orphaned), orphaned,
            )
        return True

    def update_metadata(
        self,
        scope: str,
        doc_id: str,
        *,
        enabled: Optional[bool] = None,
        occurred: Optional[str] = None,
        codex_refs: Optional[list[str]] = None,
        title: Optional[str] = None,
        report: Optional[str] = None,
        gate_on: Optional[str] = None,
        gate_window: Optional[int] = None,
        relevance_floor: Optional[float] = None,
    ) -> bool:
        """
        In-place metadata edit (toggle / event-date / codex_refs link / curation
        labels / gate spec / relevance floor). Does NOT touch the
        document text — content edits change the ID (see edit_content), so they are
        a separate, re-keying operation. Only the kwargs passed are changed; the
        rest of the metadata is preserved. Returns False if the ID is absent.

        Passing `occurred=""` CLEARS the event-date (back to `[date unknown]`);
        passing `codex_refs=[]` clears the anchor link; passing `title=""` /
        `report=""` clears that label. (None = leave untouched.)

        `title` / `report` are CURATION metadata — a human handle for the
        UI row and the source session/report for provenance. NOT used by recall
        (the title is already in the embedded prose; report is provenance only).

        Gate spec (None = untouched):
          gate_on:      a non-empty uid SETS the gate (validated: live target, no
                        self-gate, no cycle — ValueError on violation). `""` CLEARS
                        the gate, removing the gate fields (memory → ungated).
          gate_window:  the per-memory window length Y (deliberately the ONLY
                        per-memory dial). Set to an int (≥ 1); `0` CLEARS the override
                        (the floor's 0-clears idiom: windows are ≥ 1, so 0
                        is free to mean "inherit the global default"; without it a
                        set override could only be shed by clearing the whole
                        gate). The lead-in gap is FIXED at 1, not settable.
        Raises ValueError on a bad gate edge (→ HTTP 400). Validation BEFORE write.

        relevance_floor (None = untouched): the memory's own relevance
        bar, FLOOR semantics — recall judges the memory against max(global, floor)
        when the master mode toggle is on. There is NO "" sentinel for a float, so
        the clear rule is the math's own identity: `0` CLEARS the floor (a 0 floor
        is definitionally no floor — max(global, 0) == global). Valid set range is
        (0, 1]; out-of-range raises ValueError (→ HTTP 400, the gate raise-pattern).
        """
        col = self.open_scope(scope)
        got = col.get(ids=[doc_id], include=["metadatas"])
        if not got["ids"]:
            return False
        meta = dict(got["metadatas"][0] or {})

        if enabled is not None:
            meta["enabled"] = enabled
        if occurred is not None:
            # CHROMA SEMANTICS (verified): col.update() MERGES metadata —
            # popping a key from the dict does NOT delete it from the store. To
            # CLEAR a key you must pass it explicitly as None. So "" → None here.
            meta["occurred"] = occurred if occurred else None
        if codex_refs is not None:
            meta[_CODEX_REFS_KEY] = json.dumps(codex_refs) if codex_refs else None
        if title is not None:
            meta["title"] = title if title else None  # "" clears, same merge rule
        if report is not None:
            meta["report"] = report if report else None

        # ── Gate spec (gate_on + window Y only; lead-in fixed) ──────────────
        if gate_on is not None:
            if gate_on == "":
                # Clear the gate entirely — memory becomes ungated. Also drop any
                # stale gate_min_gap (a legacy field from an earlier design — the
                # lead-in is no longer per-memory; explicit-None is the Chroma clear).
                meta["gate_on"] = None
                meta["gate_window"] = None
                meta["gate_min_gap"] = None
            else:
                # Validate against THIS memory's own uid (self-gate / cycle / live).
                self._validate_gate_on(gate_on, self_uid=meta.get(_MEM_UID_KEY))
                meta["gate_on"] = gate_on
                # Scrub any legacy per-memory lead-in — the gap is fixed at 1 now.
                if meta.get("gate_min_gap") is not None:
                    meta["gate_min_gap"] = None
        if gate_window is not None:
            if gate_window == 0:
                # 0 CLEARS the per-memory override (the floor's idiom:
                # windows are ≥ 1, so 0 is free). Explicit-None is the Chroma
                # clear; the memory falls back to inheriting the global default.
                meta["gate_window"] = None
            elif gate_window < 1:
                raise ValueError("gate_window must be ≥ 1 (0 clears the override)")
            else:
                meta["gate_window"] = gate_window

        # ── Relevance floor (0 clears — the max() identity) ─────────────────
        if relevance_floor is not None:
            # explicit-None is the Chroma clear (same merge rule as occurred/"").
            meta["relevance_floor"] = self._validate_floor(relevance_floor)

        col.update(ids=[doc_id], metadatas=[meta])
        self._uid_index = None  # gate_on edges changed; resolver/walk must rebuild
        return True

    def edit_content(self, scope: str, doc_id: str, new_content: str) -> Optional[str]:
        """
        Edit a memory's TEXT. The ID is a content hash, so changing content
        necessarily re-keys the memory: we add the new-content doc (carrying the
        old metadata, minus the now-stale write `timestamp` which is refreshed)
        and delete the old. Returns the NEW id, or None if the old ID is absent.

        The content-hash CHANGES here (re-key), but the `mem_uid` rides
        along in the carried-forward metadata UNCHANGED. That is the whole point of
        the surrogate key — a `gate_on` pointing at this memory's uid keeps
        pointing at it across the edit, where a content-hash reference would
        dangle. The uid→hash resolver is invalidated so the new hash is picked up.

        Re-embeds in place (cheap/local). If new_content hashes to the old ID
        (no real change) it's a no-op returning the same ID.
        """
        col = self.open_scope(scope)
        got = col.get(ids=[doc_id], include=["metadatas"])
        if not got["ids"]:
            return None
        new_id = self._content_id(new_content)
        if new_id == doc_id:
            return doc_id  # content unchanged

        meta = dict(got["metadatas"][0] or {})  # carries mem_uid forward unchanged
        meta["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        col.add(ids=[new_id], documents=[new_content], metadatas=[meta])
        col.delete(ids=[doc_id])
        self._uid_index = None  # uid unchanged, but its content_hash moved
        return new_id

    def move(self, src_scope: str, doc_id: str, dst_scope: str) -> Optional[str]:
        """
        Move a memory between scopes. NOT free: Chroma has no cross-collection
        move, so this is get → add-to-dst (re-embeds in the destination) →
        delete-from-src. The ID is preserved (same content hash). Returns the ID
        on success, None if the source ID is absent. No-op (returns the ID) when
        src == dst.
        """
        if src_scope == dst_scope:
            return doc_id
        src = self.open_scope(src_scope)
        got = src.get(ids=[doc_id], include=["documents", "metadatas"])
        if not got["ids"]:
            return None
        dst = self.open_scope(dst_scope)
        dst.add(
            ids=[doc_id],
            documents=[got["documents"][0]],
            metadatas=[got["metadatas"][0] or {}],  # mem_uid rides along — identity survives the move
        )
        src.delete(ids=[doc_id])
        self._uid_index = None  # a uid changed scope
        return doc_id

    @staticmethod
    def _content_id(content: str) -> str:
        """Deterministic document ID from content hash (lifted from SpindL)."""
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @staticmethod
    def _validate_floor(value) -> Optional[float]:
        """
        Normalize a relevance_floor write — the ONE place the rule lives
        for both write paths (add + update_metadata). Returns the float to store,
        or None for "no floor" (the Chroma explicit-None clear).

          None / 0  → None   (0 is the max() identity — a 0 floor IS no floor)
          (0, 1]    → float  (the floor)
          otherwise → ValueError (→ HTTP 400; the gate_window raise-pattern, not
                      the /threshold clamp-pattern — a per-memory write is curation,
                      and curation rejects loudly rather than silently rounding)
        """
        if value is None:
            return None
        try:
            f = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"relevance_floor must be a number, got {value!r}")
        if f == 0:
            return None  # 0 clears — max(global, 0) == global, by definition no floor
        if not (0 < f <= 1):
            raise ValueError(f"relevance_floor must be in (0, 1] (0 clears), got {f}")
        return f

    # ── Surrogate-uid resolver + identity accessors ───────────────────────

    def _build_uid_index(self) -> dict[str, tuple[str, str]]:
        """
        Scan every scope and build {mem_uid -> (scope, content_hash)}. Chroma has
        no metadata-field index, so this is a full metadata read — instant at this
        corpus size; an on-disk index is the documented scaling seam. Memories
        with no uid (legacy pre-uid records, if any) are simply absent from the map.

        On a DUPLICATE uid across two memories (should never happen — uids are
        minted unique — but a hand-edited config or a botched migration could),
        the FIRST scope/hash wins and a loud warning fires (never silent).
        """
        index: dict[str, tuple[str, str]] = {}
        for scope in self.list_scopes():
            col = self.open_scope(scope)
            if col.count() == 0:
                continue
            res = col.get(include=["metadatas"])
            for i, content_hash in enumerate(res["ids"]):
                meta = res["metadatas"][i] or {}
                uid = meta.get(_MEM_UID_KEY)
                if not uid:
                    continue
                if uid in index:
                    logger.warning(
                        "duplicate mem_uid %s — in scope %s (hash %s) and scope %s "
                        "(hash %s); first wins",
                        uid, index[uid][0], index[uid][1], scope, content_hash,
                    )
                    continue
                index[uid] = (scope, content_hash)
        return index

    def _uid_map(self) -> dict[str, tuple[str, str]]:
        """The uid resolver, built lazily and cached until the next write."""
        if self._uid_index is None:
            self._uid_index = self._build_uid_index()
        return self._uid_index

    def resolve_uid(self, uid: str) -> Optional[tuple[str, str]]:
        """
        (scope, content_hash) for a `mem_uid`, or None if no live memory carries
        it — a DANGLING uid (e.g. a gate_on whose target A was deleted). Callers
        MUST treat None loudly, never silently: a dangling gate is surfaced,
        not swallowed.
        """
        return self._uid_map().get(uid)

    def uid_exists(self, uid: str) -> bool:
        """Does a live memory carry this uid? (Referential-integrity check on write.)"""
        return uid in self._uid_map()

    def uid_for(self, scope: str, doc_id: str) -> Optional[str]:
        """
        The stable `mem_uid` of the memory addressed by (scope, content-hash), or
        None if the memory is absent or somehow carries no uid. The inverse of
        resolve_uid — used to record a shipped memory's activation under its uid.
        """
        col = self.open_scope(scope)
        got = col.get(ids=[doc_id], include=["metadatas"])
        if not got["ids"]:
            return None
        return (got["metadatas"][0] or {}).get(_MEM_UID_KEY)

    def gate_on_of(self, uid: str) -> Optional[str]:
        """
        The `gate_on` (the uid of gate-memory A) declared by the memory whose
        identity is `uid`, or None if that memory is ungated / absent. Used by the
        cycle-detection walk in the referential-integrity validator.
        """
        loc = self.resolve_uid(uid)
        if loc is None:
            return None
        scope, content_hash = loc
        col = self.open_scope(scope)
        got = col.get(ids=[content_hash], include=["metadatas"])
        if not got["ids"]:
            return None
        go = (got["metadatas"][0] or {}).get("gate_on")
        return go if isinstance(go, str) and go else None

    # ── Application-level referential integrity for gate_on ───────────────
    #
    # Chroma is a vector store, NOT a relational DB — no FK constraints, so the
    # "gate_on must point at a live memory, no self-gate, no cycles" guarantees
    # are HAND-ROLLED here and enforced at the write chokepoint (add /
    # update_metadata). A violation raises ValueError → the API maps it to HTTP
    # 400 (the established pattern). A dangling/invalid gate is surfaced LOUDLY at
    # write time, never allowed to rot silently into a permanently-suppressed B.

    def _validate_gate_on(self, gate_on: str, self_uid: Optional[str]) -> None:
        """
        Validate a `gate_on` edge before it is written.

        Args:
            gate_on:  the uid of gate-memory A that B wants to depend on.
            self_uid: B's OWN uid (so a self-gate is rejected). None when B's uid
                      is not yet known/relevant (a fresh add mints a brand-new uid
                      that cannot collide with an existing target).

        Raises ValueError on: empty/non-str gate_on; A does not exist (dangling);
        self-gate (A == B); or a cycle (following gate_on pointers from A leads
        back to B). Single-gate-per-memory makes the gate graph functional (≤1
        out-edge per node), so a cycle is a simple pointer-walk with a visited set.
        """
        if not isinstance(gate_on, str) or not gate_on:
            raise ValueError("gate_on must be a non-empty mem_uid")
        if self_uid is not None and gate_on == self_uid:
            raise ValueError("a memory cannot gate on itself (self-gate)")
        if not self.uid_exists(gate_on):
            raise ValueError(
                f"gate_on references unknown mem_uid '{gate_on}' — no live memory "
                "carries it (a dangling gate is rejected at write time, not stored)"
            )
        # Cycle walk: from A, follow gate_on pointers. If we ever reach B (self_uid)
        # or revisit a node, the new B→A edge would close a cycle. (B's own edge
        # isn't stored yet, so we seed `visited` with B and start the walk at A.)
        visited: set[str] = set()
        if self_uid is not None:
            visited.add(self_uid)
        cursor: Optional[str] = gate_on
        while cursor is not None:
            if cursor in visited:
                raise ValueError(
                    f"gate_on would create a cycle (… → {cursor} → … → this memory)"
                )
            visited.add(cursor)
            cursor = self.gate_on_of(cursor)
