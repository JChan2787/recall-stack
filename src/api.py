"""
api.py — FastAPI service for recall-stack.

Endpoints:
    GET  /health      — service liveness + embed-server READINESS (real embed POST).
    POST /recall      — embed → semantic recall → follow codex_refs → assembled
                        additionalContext. The wedge (Phase 1) + Codex (Phase 2).
    POST /seed        — add a prose memory to a scope (testing / manual curation).
    POST /seed-codex  — add a Codex entry (Phase 2 seeding / manual curation).
    GET  /scopes      — list scopes + counts.
    GET  /codex       — list Codex entries + index enable state (inspection).

The /recall response shape is the contract the UserPromptSubmit hook depends on:
a JSON object with an `additionalContext` string.
"""

import logging
import threading
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .chunker import chunk_text, count_tokens
from .codex_store import VALID_SELECTIVE_LOGIC, CodexEntry, CodexStore
from .config import load_config
from .config_writer import ConfigWriteError, write_embed_keys, write_keys
from .embedding_client import EmbeddingClient, EmbeddingError
from .force_state import ForceState
from .gate import DEFAULT_MIN_GAP, GateSpec, GateTracker
from .memory_store import HNSW_SYNC_THRESHOLD, MemoryStore, ModelMismatchError
from .recall import _resolve_gate_spec, effective_threshold, memory_floor
from .recall import recall as run_recall
from .recall import threshold_to_max_distance
from .rerank_client import RerankClient, RerankError
from .salience import SalienceConfig, SalienceTracker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("recall-stack")

config = load_config()
embedder = EmbeddingClient(
    base_url=config.embed_base_url,
    timeout=config.embed_timeout,
    model=config.embed_model,
    expected_dim=config.embed_dim,
)
store = MemoryStore(
    memory_dir=config.memory_dir,
    embedding_client=embedder,
    embedding_model=config.embed_model,
    embedding_dim=config.embed_dim,
)
codex_store = CodexStore(codex_dir=config.codex_dir)

# The rerank client (a pure HTTP client of the separate rerank server,
# default 5562). Always built (like `embedder`); whether recall CALLS it is the
# service_state.rerank_enabled toggle, not the client's existence (so the A/B lever
# works: server up, toggle off). Re-pointable at runtime via /rerank/config, which
# rebuilds this exactly as the Connection tab rebuilds `embedder`.
rerank_client = RerankClient(
    base_url=config.rerank_base_url,
    timeout=config.rerank_timeout,
    model=config.rerank_model,
    instruct=config.rerank_instruct,
)


class EmbedState:
    """
    Live, runtime-MUTABLE embedding-endpoint identity (backs the Connection tab).

    config.* holds the BOOT values (read once into frozen Config). The Connection
    tab can re-point the running service at a different embed endpoint/model — when
    it does, it rebuilds the module-level `embedder` + `store` and updates THESE
    fields so /health reports what's actually live, not the stale boot config. Same
    boot-frozen-flag-freed pattern as ServiceState (sweep / threshold).
    """

    def __init__(self, base_url: str, model: str, dim: int):
        self.base_url = base_url
        self.model = model
        self.dim = dim


embed_state = EmbedState(config.embed_base_url, config.embed_model, config.embed_dim)


class ReembedJob:
    """
    Live state of an in-flight corpus re-embed (the Connection-tab Apply that
    changes the model). The big re-embed used to run INLINE on the /embed/config
    request thread: at full-corpus scale (hundreds of memories, one embed round-trip
    each, worse on a remote endpoint) that single request could run for minutes, with
    the button stuck on "Re-embedding…" and a real risk of a browser/proxy timeout
    firing while the migration was still churning — the UI looking frozen on work
    that was actually fine.

    Now: /embed/config validates + probes + clears the confirm gate synchronously
    (fast, must fail BEFORE touching anything), then hands the migration to a worker
    thread and returns instantly. This object is the channel the worker writes
    progress into and GET /embed/config/progress reads — the browser polls it and
    draws a real done/total bar. The reembed_all `progress=` callback (already fires
    per-scope-batch in memory_store) feeds `update()`.

    One job at a time: `start()` is the single-in-flight guard (a second Apply while
    one runs is refused). All mutation goes through the lock — the worker writes from
    its thread while the poll endpoint (and a concurrent /recall) read.

    `status`: idle → running → (done | error). Lost on restart, like salience/force
    state; a migration that's mid-flight when the service dies is NOT resumed (the
    atomic temp-swap in reembed_all means the on-disk corpus is intact on the old
    model either way — the worst case is the operator re-clicks Apply).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status: str = "idle"
        self.done: int = 0
        self.total: int = 0
        self.scope: str = ""        # the scope currently being re-embedded
        self.note: str = ""         # final note: success summary or the error text
        self.target_model: str = ""  # what we're migrating TO (for the UI label)

    def start(self, total: int, target_model: str) -> bool:
        """Claim the single in-flight slot. Returns False if one is already running."""
        with self._lock:
            if self.status == "running":
                return False
            self.status = "running"
            self.done = 0
            self.total = total
            self.scope = ""
            self.note = ""
            self.target_model = target_model
            return True

    def update(self, done: int, total: int, scope: str) -> None:
        """The reembed_all progress callback target — per-scope-batch tick."""
        with self._lock:
            self.done = done
            self.total = total
            self.scope = scope

    def finish(self, note: str) -> None:
        with self._lock:
            self.status = "done"
            self.note = note

    def fail(self, note: str) -> None:
        with self._lock:
            self.status = "error"
            self.note = note

    def is_running(self) -> bool:
        with self._lock:
            return self.status == "running"

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "status": self.status,
                "done": self.done,
                "total": self.total,
                "scope": self.scope,
                "note": self.note,
                "target_model": self.target_model,
            }


reembed_job = ReembedJob()


def _new_salience_tracker() -> SalienceTracker | None:
    """Build a fresh tracker from config, or None when salience is disabled."""
    if not config.salience_enabled:
        return None
    return SalienceTracker(
        SalienceConfig(
            floor=config.salience_floor,
            decay=config.salience_decay,
            recovery=config.salience_recovery,
        )
    )


# Session-scoped salience state (in-memory; reset at SessionStart via /reset-session).
# Mutable module global so the SessionStart hook can drop + rebuild it.
salience_tracker = _new_salience_tracker()


def _new_gate_tracker() -> GateTracker | None:
    """Build a fresh GateTracker, or None when the gate is disabled.
    Session-scoped like salience: dropped + rebuilt at SessionStart so a new
    session opens with no windows and turn 0."""
    return GateTracker() if config.gate_enabled else None


# Session-scoped conditional-gate state (in-memory; reset at SessionStart).
gate_tracker = _new_gate_tracker()

# Pending force targets (Phase 3.5 Half B) — armed by /force, consumed next /recall.
force_state = ForceState()


class ServiceState:
    """
    Live, runtime-MUTABLE service state — the bits the Phase-4 UI flips WHILE the
    service runs. Config (frozen) is the boot default; this is the wall switch.

    Holds the bits in Config that are read once at boot into a frozen dataclass
    and never re-read, so flipping them used to mean a service RESTART (the
    boot-frozen-flag prerequisite Phase 4 had to clear). Moving them here makes
    them live setters — a UI control flips them per click:
      - `lexical_sweep_enabled` — the Phase-3 keyword sweep on/off.
      - `relevance_threshold` — the cosine relevance cutoff. 0.0 =
        accept all, 1.0 = exact only; recall ships a memory iff its cosine
        distance ≤ 1.0·(1−threshold). A live slider tunes it (the calibration
        control); the EVAL found 0.3 too loose for thin queries (cutoff 0.70 lets
        a ~0.61 near-miss through).
    The per-entry / per-index Codex toggles are ALREADY live (CodexStore disk
    hot-reload); the salience knobs live on the tracker; these are the boot-frozen
    flags, now freed.
    """

    def __init__(
        self,
        lexical_sweep_enabled: bool,
        relevance_threshold: float,
        top_k: int,
        chunk_max_tokens: int,
        chunk_overlap: int,
        max_input_tokens: int,
        gate_enabled: bool,
        gate_window: int,
        rerank_enabled: bool,
        rerank_threshold: float,
        relevance_floor_enabled: bool,
    ):
        self.lexical_sweep_enabled = lexical_sweep_enabled
        self.relevance_threshold = relevance_threshold
        # The per-memory floor MASTER mode toggle (Global vs Per-Memory
        # thresholds), freed from frozen Config so the Controls threshold-card switch
        # flips it live (same boot-frozen-flag-freed pattern as gate_enabled). OFF →
        # floors dormant, byte-identical to the floors-never-existed behavior;
        # per-memory floor VALUES stay untouched in metadata either way (a mode flip
        # never erases curation).
        self.relevance_floor_enabled = relevance_floor_enabled
        # The reranker master toggle + keep-line, freed from frozen Config
        # so the Connection-tab toggle + slider tune them live (same boot-frozen-flag-
        # freed pattern as gate_enabled / relevance_threshold — no restart). The
        # endpoint URL/model/instruct live on the rerank_client (re-pointed via
        # /rerank/config, like embed_state); these two are the live wall-switches.
        self.rerank_enabled = rerank_enabled
        self.rerank_threshold = rerank_threshold
        # Conditional gate master switch + global default window (turns).
        # Freed from frozen Config (same boot-frozen-flag pattern as the others) so
        # the Controls-tab toggle/stepper tune them live, no restart.
        self.gate_enabled = gate_enabled
        self.gate_window = gate_window
        # top_k — how many memories to retrieve per scope on recall. Was read
        # from frozen config; freed here so a UI stepper tunes it live (same pattern
        # as relevance_threshold / lexical_sweep — no restart).
        self.top_k = top_k
        # chunking knobs (Phase 5) — the ingest-stage cutter's per-chunk token
        # cap + forced-split overlap. Freed from frozen config so the Controls-tab
        # steppers tune them live and the preview reflects the change instantly.
        self.chunk_max_tokens = chunk_max_tokens
        self.chunk_overlap = chunk_overlap
        # max_input_tokens — the oversized-input recall guard. A raw
        # prompt over this token count (tiktoken) makes /recall SKIP retrieval (no
        # embed, no sweep) + emit an explicit skip marker. Freed from frozen config so the
        # Controls-tab stepper tunes it live — same boot-frozen-flag-freed pattern as
        # top_k / threshold. No restart.
        self.max_input_tokens = max_input_tokens


service_state = ServiceState(
    lexical_sweep_enabled=config.lexical_sweep_enabled,
    relevance_threshold=config.relevance_threshold,
    top_k=config.top_k,
    chunk_max_tokens=config.chunk_max_tokens,
    chunk_overlap=config.chunk_overlap,
    max_input_tokens=config.max_input_tokens,
    gate_enabled=config.gate_enabled,
    gate_window=config.gate_window,
    rerank_enabled=config.rerank_enabled,
    rerank_threshold=config.rerank_threshold,
    relevance_floor_enabled=config.relevance_floor_enabled,
)


class LastRecall:
    """
    The most recent /recall {prompt, block} — held in memory to power the Phase-4
    UI's user-turn PREVIEW panel. This is the ONLY observability the operator has
    into what the recall service injects into their messages (the VSCode Claude Code
    extension does not surface the assembled prompt, unlike the visible pipeline in
    SpindL, which this is adapted from).

    SCOPE (a locked design decision): the preview shows the assembled
    USER-TURN payload — the recall block this service produced + the prompt it was
    handed, stacked the way the harness stacks them (block prepends, message last).
    The global date/time hook line is OMITTED (deliberately out of scope). That
    omission is what keeps this 100%% service-side ground truth: both halves are
    things this service already owns — no transcript parsing, no sibling-hook
    capture, no reconstruction guesswork. It is NOT the full model context (system
    prompt / tools / history / model internals are a black box, out of scope).

    In-memory, last-write-wins, lost on restart (like salience/force state). One
    slot — the UI shows the latest fire.
    """

    def __init__(self) -> None:
        self.prompt: str = ""
        self.block: str = ""
        self.has_fired: bool = False

    def record(self, prompt: str, block: str) -> None:
        self.prompt = prompt
        self.block = block
        self.has_fired = True


last_recall = LastRecall()

@asynccontextmanager
async def _lifespan(_: FastAPI):
    """
    The ONE lifecycle owner (replaces the deprecated @app.on_event
    startup hook — there was never a shutdown half at all). Entry = the HNSW
    boot sweep, now including the migration janitor. Exit = the symmetric
    teardown: reap migration temps + flush indexes, best-effort, never blocks
    exit. The exit half only runs on a GRACEFUL stop (Ctrl-C / SIGTERM, handled
    by uvicorn); a hard kill skips it entirely — which is why the boot half is
    the load-bearing one and this is only the courtesy fast-path.
    """
    _index_maintenance()
    yield
    _shutdown_sweep()


app = FastAPI(title="recall-stack", version="0.16.0", lifespan=_lifespan)

# CORS — the Phase-4 web UI is a separate origin (Next.js dev server / built app
# on its own port) hitting this service on 5560. Loopback-only tool, single user;
# allow-all is acceptable here (not internet-exposed — keep the port loopback-only
# and audit it). Without this, every browser fetch() to the API is blocked at the preflight.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class IndexHealth:
    """
    Live HNSW index health, surfaced on /health.

    `available` flips False the moment a vector query raises the un-synced-segment
    error ("hnsw segment reader: Nothing found on disk") so the GUI can show
    "recall index unavailable — restart" instead of pretending the corpus is
    empty. The graceful-degrade still returns [] (the turn survives), but the
    SILENCE is the dangerous part — this field reports the failure loudly. Set back True on
    boot after the resync/warm sweep. `last_error` keeps the raw message for the
    GUI; `boot_resync`/`boot_warm`/`boot_reap` record what the startup sweep did.
    """

    def __init__(self) -> None:
        self.available: bool = True
        self.last_error: Optional[str] = None
        self.boot_resync: dict = {}
        self.boot_flush: dict = {}
        self.boot_reap: list = []
        # What the boot migration janitor did — {reaped, recovered,
        # unclaimed, errors}. "recovered" non-empty = a mid-commit crash was
        # healed and the corpus may need its embed config re-pointed.
        self.boot_mig: dict = {}

    def mark_unavailable(self, err: str) -> None:
        self.available = False
        self.last_error = err

    def mark_available(self) -> None:
        self.available = True
        self.last_error = None


index_health = IndexHealth()


def _index_maintenance() -> None:
    """
    Boot-time HNSW hygiene (invoked from the lifespan owner): run
    the migration janitor (reap/recover temps a hard-killed re-embed left
    behind), reap orphan segment dirs, flip existing scopes off the 1000
    sync_threshold, then FORCE-FLUSH each un-synced scope so its index
    materializes to disk (a low threshold alone can't flush a scope that never
    receives threshold-many writes — see force_flush_indexes). After this, the
    first real recall reads a synced on-disk index, not a WAL-only one that dies
    when disturbed. The janitor runs FIRST so the later steps never pad-write or
    resync a temp that's about to be deleted. All best-effort — a failure here
    must never block the service from coming up (recall's graceful-degrade is
    the backstop), so each step is logged and the sweep continues.
    """
    try:
        index_health.boot_mig = store.reap_migration_temps()
        if index_health.boot_mig.get("unclaimed"):
            logger.warning(
                "migration janitor: mig-* collection(s) on disk with no manifest claim "
                "(left untouched — not provably ours): %s",
                index_health.boot_mig["unclaimed"],
            )
    except Exception as e:
        logger.warning("startup migration janitor failed: %s", e)
    try:
        index_health.boot_reap = store.reap_orphan_segment_dirs()
    except Exception as e:
        logger.warning("startup index reap failed: %s", e)
    try:
        index_health.boot_resync = store.resync_existing_scopes()
    except Exception as e:
        logger.warning("startup index resync failed: %s", e)
    try:
        index_health.boot_flush = store.force_flush_indexes()
    except Exception as e:
        logger.warning("startup index flush failed: %s", e)
    index_health.mark_available()
    flushed = sum(1 for v in index_health.boot_flush.values() if v == "flushed")
    logger.info(
        "index boot sweep: reaped=%d resynced=%s flushed=%d (detail=%s) | "
        "migration janitor: %s",
        len(index_health.boot_reap),
        index_health.boot_resync or "{}",
        flushed,
        index_health.boot_flush,
        index_health.boot_mig or "{}",
    )


def _shutdown_sweep() -> None:
    """
    Graceful-shutdown teardown — the symmetric partner the boot sweep
    never had. Best-effort by design: every step is try/except-logged; nothing
    here may block or fail the exit. This is the COURTESY path — a hard kill
    skips it and the next boot sweep covers everything it would have done.

    If a corpus re-embed is in flight, the whole sweep is SKIPPED: the daemon
    worker dies with the process (the chosen policy — the corpus is atomic-safe,
    originals untouched until the commit), and flushing/reaping collections the
    worker is actively writing would only race it. The manifest it wrote stays
    on disk and the NEXT boot's janitor cleans up — that path is the guarantee.
    """
    if reembed_job.is_running():
        logger.warning(
            "shutdown: re-embed in flight — daemon worker dies with the "
            "process (corpus atomic-safe); next boot's janitor reaps its temps"
        )
        return
    try:
        res = store.reap_migration_temps()
        if res["reaped"] or res["recovered"] or res["errors"]:
            logger.info("shutdown janitor: %s", res)
    except Exception as e:  # noqa: BLE001 — teardown must never fail the exit
        logger.warning("shutdown janitor failed: %s", e)
    try:
        result = store.force_flush_indexes()
        n = sum(1 for v in result.values() if v == "flushed")
        logger.info("shutdown flush: %d scope(s) flushed (detail=%s)", n, result)
    except Exception as e:  # noqa: BLE001
        logger.warning("shutdown flush failed: %s", e)


def _inbound_ref_counts() -> dict[str, int]:
    """
    Tally how many memories (across all scopes) anchor each Codex entry via
    `codex_refs`. Feeds the Phase-4 curation warning (an entry with 0 inbound
    refs is unreachable by the primary pointer-follow path). Lives here, not in
    CodexStore, because the refs live in the MEMORY store.
    """
    counts: dict[str, int] = {}
    for scope in store.list_scopes():
        for mem in store.list_all(scope):
            for ref in mem["metadata"].get("codex_refs", []) or []:
                counts[ref] = counts.get(ref, 0) + 1
    return counts


def _rerank_health() -> dict:
    """
    Two-signal rerank health. NEVER collapse the two:
      enabled   — the toggle (intent: "call the reranker"). Pure software state.
      reachable — a LIVE GET /health to the rerank server: True iff the model is
                  loaded (readiness, not mere liveness). Probed every /health call.
    The combination drives the UI: enabled && !reachable = "you turned this on but
    5562 isn't answering" (a warning state — recall degrades-to-skip that turn, the
    turn survives). The reachable ping is best-effort and never raises (reachable()
    catches its own errors). When DISABLED we still report reachable so the operator
    can see the server is up before flipping the toggle (the A/B lever needs that).
    """
    enabled = service_state.rerank_enabled
    reachable, detail = rerank_client.reachable()
    return {
        "enabled": enabled,
        "reachable": reachable,
        "detail": detail,
        "base_url": rerank_client.base_url,
        "model": rerank_client.model,
        "threshold": service_state.rerank_threshold,
        "instruct_set": bool(rerank_client.instruct),  # is a rerank instruction configured?
        # The explicit warning the UI keys off (the gap between intent and reality
        # must never be invisible).
        "warning": (
            "rerank enabled but server unreachable — recall is degrading to "
            "unreranked this session" if (enabled and not reachable) else None
        ),
    }


class RecallRequest(BaseModel):
    prompt: str = ""


class RecallResponse(BaseModel):
    additionalContext: str = ""


class SeedRequest(BaseModel):
    scope: str = "test"
    content: str
    occurred: str | None = None  # event-date; omit when unknown
    codex_refs: list[str] | None = None  # Phase 2: Codex entry IDs this anchors
    title: str | None = None  # curation label (UI row handle); not used by recall
    report: str | None = None  # provenance (source document/report identifier)


class SeedResponse(BaseModel):
    id: str
    scope: str


class SeedCodexRequest(BaseModel):
    id: str
    content: str
    index: str = "default"
    enabled: bool = True
    keywords: list[str] = []  # PRIMARY lexical-sweep keys; unused by pointer-follow
    # Selective (AND/NOT) logic for the sweep. Default off → primary-only,
    # unchanged behavior. selective_logic ∈ {AND_ANY, AND_ALL, NOT_ANY, NOT_ALL}.
    selective: bool = False
    secondary_keys: list[str] = []
    selective_logic: str = "AND_ANY"


class SeedCodexResponse(BaseModel):
    id: str
    index: str


@app.get("/health")
def health() -> dict:
    """Service up; report embed-server READINESS (real embed POST), not just liveness."""
    ready, detail = embedder.readiness_check()
    return {
        "service": "ok",
        "embed_server": "ready" if ready else "not_ready",
        "embed_detail": detail,
        "embed_url": embed_state.base_url,  # LIVE endpoint (Connection tab can re-point)
        "embed_model": embed_state.model,  # portability: configured model + dim
        "embed_dim": embed_state.dim,
        "scopes": store.enabled_scopes(),  # enabled-from-store, not the stale config list
        "lexical_sweep": service_state.lexical_sweep_enabled,  # runtime-mutable (Phase 4)
        "relevance_threshold": service_state.relevance_threshold,  # runtime-mutable
        "relevance_floor_enabled": service_state.relevance_floor_enabled,  # per-memory floor mode (runtime-mutable)
        "top_k": service_state.top_k,  # runtime-mutable (recall breadth)
        "max_distance": threshold_to_max_distance(  # the cosine cutoff the threshold maps to
            service_state.relevance_threshold
        ),
        "salience": {  # Phase 3.5 anti-clutter (default ON)
            "enabled": config.salience_enabled,
            "floor": config.salience_floor,
            "decay": config.salience_decay,
            "recovery": config.salience_recovery,
            "tracked": len(salience_tracker.snapshot()) if salience_tracker else 0,
        },
        "gate": {  # conditional gate (default OFF; runtime-mutable)
            "enabled": service_state.gate_enabled,
            "default_window": service_state.gate_window,
            "turn": gate_tracker.now() if gate_tracker else 0,
            "open_holds": len(gate_tracker.active_holds()) if gate_tracker else 0,
        },
        "rerank": _rerank_health(),  # two signals: enabled (intent) + reachable (live ping)
        "force_pending": {  # Phase 3.5 Half B — armed, awaiting next /recall
            "mem": len(force_state.mem_ids),
            "codex": len(force_state.codex_ids),
        },
        "reembed": reembed_job.snapshot(),  # in-flight corpus re-embed status
        "chunking": {  # Phase 5 — ingest-stage chunker knobs (runtime-mutable)
            "max_tokens": service_state.chunk_max_tokens,
            "overlap": service_state.chunk_overlap,
        },
        "max_input_tokens": service_state.max_input_tokens,  # oversized-input recall guard (runtime-mutable)
        "index": {  # HNSW health (the explicit channel for the silent-degrade)
            "available": index_health.available,
            "last_error": index_health.last_error,
            "sync_threshold": HNSW_SYNC_THRESHOLD,
            "boot_resynced": index_health.boot_resync,  # {scope: old_threshold} flipped at boot
            "boot_flushed": index_health.boot_flush,  # {scope: flushed|already|empty|error}
            "boot_reaped": len(index_health.boot_reap),
            # Boot migration janitor. "recovered" non-empty = a
            # mid-commit crash was healed; that data is on the migration's TARGET
            # model and the embed config may need re-pointing.
            "boot_migration": index_health.boot_mig,
        },
    }


@app.post("/recall", response_model=RecallResponse)
def recall_endpoint(req: RecallRequest) -> RecallResponse:
    """Embed the prompt, recall over enabled scopes, follow codex_refs, frame it."""
    # ── Oversized-input recall guard ────────────────────────────────────────
    # Count the RAW prompt with tiktoken FIRST. A paste over the live cap would
    # silently truncate at the embed server's context window AND dilute the query
    # into a directionless centroid — recall whiffs precisely when a big paste also
    # carries a real question. So over-threshold → SKIP retrieval entirely (no
    # embed, no lexical sweep — a giant paste is a keyword minefield too) and emit
    # an EXPLICIT marker, not a silently-empty block (absence can't tell
    # "no match" from "input broke the embedder"). The marker turns silent failure
    # into a visible, deliberate skip. The force path is intentionally NOT consumed
    # here — an oversized turn shouldn't burn a /force armed last turn; it
    # stays pending for the next normal-sized turn.
    n_tokens = count_tokens(req.prompt)
    if n_tokens > service_state.max_input_tokens:
        block = (
            f"[Recall skipped — your input is ~{n_tokens} tokens, over the "
            f"{service_state.max_input_tokens}-token recall limit. Embedding it "
            "would truncate and dilute the query, so memory recall was deliberately "
            "skipped this turn (not 'nothing found'). Ask in a smaller message if "
            "you need recalled context.]"
        )
        last_recall.record(req.prompt, block)
        return RecallResponse(additionalContext=block)

    # Consume any pending force targets (armed by /force last turn). One-shot:
    # they ship THIS turn, gate-bypassed + salience-neutral, then clear.
    forced_mem_ids, forced_codex_ids = force_state.consume()

    try:
        ctx = run_recall(
            store=store,
            scopes=store.enabled_scopes(),  # store-resident enable gate, not config.scopes
            message=req.prompt,
            top_k=service_state.top_k,  # runtime-mutable (the Controls stepper)
            relevance_threshold=service_state.relevance_threshold,  # runtime-mutable (Phase 4)
            # Per-memory floor mode (the Controls threshold-card master
            # switch). False → floors dormant, behavior-identical to floors-off.
            floor_enabled=service_state.relevance_floor_enabled,
            codex_store=codex_store,
            lexical_sweep=service_state.lexical_sweep_enabled,  # runtime-mutable (Phase 4)
            salience=salience_tracker,
            forced_mem_ids=forced_mem_ids,
            forced_codex_ids=forced_codex_ids,
            # Pass the gate ONLY when the live master switch is on. The
            # tracker is session-scoped (reset at SessionStart); None → ungated recall,
            # behavior-identical to gate-off.
            gate=gate_tracker if service_state.gate_enabled else None,
            gate_default_window=service_state.gate_window,
            # Pass the rerank client ONLY when the live toggle is on (the
            # A/B lever: server can be up while the toggle is off). None → unreranked
            # recall, behavior-identical to rerank-off. recall() catches any
            # RerankError internally and ships survivors unreranked (degrade-safe).
            rerank_client=rerank_client if service_state.rerank_enabled else None,
            rerank_threshold=service_state.rerank_threshold,
        )
    except IndexUnavailableError as e:
        # The HNSW index is un-synced — recall.py already logged LOUD.
        # The turn MUST still survive, so we degrade to an empty injection
        # like any other recall failure — but we flip the health flag so /health
        # (and the GUI) shows "index unavailable — restart" instead of pretending
        # the corpus is empty. The flag self-heals: a later successful recall (or a
        # restart's boot sweep) flips it back. THIS is the fix for the recurring
        # silent-death failure mode.
        index_health.mark_unavailable(str(e.original))
        ctx = ""
    else:
        # A clean recall means the index is readable again — clear any stale flag.
        if not index_health.available:
            index_health.mark_available()
    # Capture for the Phase-4 preview panel (the assembled user-turn payload, date-
    # hook omitted). Last-write-wins; this is the operator's only window into what
    # the service injected.
    last_recall.record(req.prompt, ctx)
    return RecallResponse(additionalContext=ctx)


class ForceRequest(BaseModel):
    kind: str  # "mem" | "codex"
    # For kind="mem": a semantic query string (embedded → top-N memory IDs armed).
    query: str = ""
    top_n: int = 3
    # For kind="codex": explicit Codex entry IDs to arm (keyword resolution is the
    # hook's job before it gets here; the service arms IDs).
    codex_ids: list[str] = []


class ForceResponse(BaseModel):
    armed_mem_ids: list[str] = []
    armed_codex_ids: list[str] = []
    note: str = ""


@app.post("/force", response_model=ForceResponse)
def force_endpoint(req: ForceRequest) -> ForceResponse:
    """
    Arm a force target (Phase 3.5 Half B). The /force-x slash command turn routes
    here; the armed target ships on the NEXT normal /recall, gate-bypassed and
    salience-neutral. This turn injects nothing (the command turn is quiet).

    kind="mem": embed `query`, match top_n memories across enabled scopes, arm
        their IDs. (Forcing works by PROSE — "show me that thing about X".)
    kind="codex": arm the explicit `codex_ids`.

    Graceful: an embed failure on a mem-force arms nothing (logged), still 200 —
    a broken force must never error the command turn.
    """
    if req.kind == "mem":
        if not req.query.strip():
            return ForceResponse(note="empty force query — nothing armed")
        try:
            hits = store.query_scopes(store.enabled_scopes(), req.query, top_k=req.top_n)  # store-resident enable gate
        except Exception as e:
            logger.warning("force-mem query failed: %s", e)
            return ForceResponse(note=f"force-mem query failed: {e}")
        ids = [h["id"] for h in hits[: req.top_n]]
        force_state.arm_mem(ids)
        return ForceResponse(armed_mem_ids=ids, note=f"armed {len(ids)} memory(ies)")
    elif req.kind == "codex":
        ids = [c for c in req.codex_ids if c]
        force_state.arm_codex(ids)
        return ForceResponse(armed_codex_ids=ids, note=f"armed {len(ids)} codex entry(ies)")
    return ForceResponse(note=f"unknown force kind '{req.kind}'")


@app.post("/reset-session")
def reset_session_endpoint() -> dict:
    """
    Reset salience state — the SessionStart (source=startup) seam. The
    SessionStart hook POSTs here once at session boot so a fresh session starts
    with full salience (no memory dice-suppressed by a prior session's habituation).
    No-op (still 200) when salience is disabled.
    """
    global salience_tracker, force_state, gate_tracker
    salience_tracker = _new_salience_tracker()
    gate_tracker = _new_gate_tracker()  # fresh session → no windows, turn 0
    force_state = ForceState()  # drop any force armed by the prior session
    return {
        "reset": True,
        "salience_enabled": config.salience_enabled,
        "gate_enabled": service_state.gate_enabled,
    }


@app.get("/last-recall")
def last_recall_endpoint() -> dict:
    """
    The most recent /recall as the assembled USER-TURN PREVIEW (Phase-4 panel).

    Returns the recall `block` this service produced + the `prompt` it received +
    `assembled` = the two stacked the way the harness stacks them (block prepends,
    message last). The date/time hook line is OMITTED by design —
    so `assembled` is exact, service-owned ground truth, NOT the literal full
    harness render. `has_fired` is False until the first /recall since boot.
    """
    assembled = ""
    if last_recall.has_fired:
        # Block prepends, the user's typed message lands last — exactly the slot
        # order the harness uses for an additionalContext UserPromptSubmit hook.
        # (Block already ends with its footer + newline when non-empty.)
        assembled = f"{last_recall.block}{last_recall.prompt}"
    return {
        "has_fired": last_recall.has_fired,
        "prompt": last_recall.prompt,
        "block": last_recall.block,
        "assembled": assembled,
        "note": (
            "user-turn preview (recall block + your message; date/time-hook line "
            "omitted). NOT the full model context."
        ),
    }


@app.post("/seed", response_model=SeedResponse)
def seed_endpoint(req: SeedRequest) -> SeedResponse:
    """
    Add a prose memory to a scope (testing / manual curation). Free-typing a new
    scope name here creates it (add → open_scope → get_or_create). An invalid
    scope name returns HTTP 400 with the reason (NOT a 500 — the frontend surfaces
    a clean toast; the spaced-name hole).
    """
    # Curation labels ride in the generic metadata dict (store.add persists
    # any keys). Only include non-empty ones so a bare seed stays clean.
    meta: dict = {}
    if req.title:
        meta["title"] = req.title
    if req.report:
        meta["report"] = req.report
    try:
        doc_id = store.add(
            req.scope,
            req.content,
            metadata=meta or None,
            occurred=req.occurred,
            codex_refs=req.codex_refs,
        )
    except ValueError as e:
        # Covers an invalid scope name AND a bad gate_on edge (dangling
        # target / self-gate / cycle) — both are write-time rejects surfaced as 400.
        raise HTTPException(status_code=400, detail=str(e))
    # Force THIS scope's index to disk after the add, so a single
    # runtime curation write isn't left WAL-only until the next restart (the gap a
    # low sync_threshold alone leaves — a scope never accumulates threshold-many
    # writes in one session). Unconditional; best-effort (never fails the write).
    store.flush_scope(req.scope)
    return SeedResponse(id=doc_id, scope=req.scope)


@app.post("/seed-codex", response_model=SeedCodexResponse)
def seed_codex_endpoint(req: SeedCodexRequest) -> SeedCodexResponse:
    """Add (upsert) a Codex entry; auto-registers its index as enabled if new."""
    logic = req.selective_logic if req.selective_logic in VALID_SELECTIVE_LOGIC else "AND_ANY"
    entry = CodexEntry(
        id=req.id,
        content=req.content,
        index=req.index,
        enabled=req.enabled,
        keywords=req.keywords,
        selective=req.selective,
        secondary_keys=req.secondary_keys,
        selective_logic=logic,
    )
    codex_store.add(entry)
    return SeedCodexResponse(id=entry.id, index=entry.index)


@app.get("/scopes")
def scopes_endpoint() -> dict:
    """
    List scopes that exist on disk, their document counts, and per-scope recall
    enable state. `scopes` stays {name: count} for back-compat; the
    parallel `enabled` map ({name: bool}) drives the per-scope toggle in the UI.

    Per-scope isolation: one unopenable scope (model-mismatch after a
    healed mid-commit recovery, index damage) must NOT 500 the whole listing —
    this is the page that EXPLAINS the problem, so it has to stay up to do it. A
    sick scope stays LISTED (it must remain deletable/toggleable) with count -1
    and its error in the parallel `errors` map.
    """
    counts: dict[str, int] = {}
    errors: dict[str, str] = {}
    for name in store.list_scopes():
        try:
            counts[name] = store.count(name)
        except Exception as e:  # noqa: BLE001 — isolate, report, keep listing
            logger.warning("scopes: count failed for '%s': %s", name, e)
            counts[name] = -1  # sentinel: listed-but-unopenable (see errors)
            errors[name] = str(e)
    return {
        "scopes": counts,
        "enabled": {name: store.is_scope_enabled(name) for name in counts},
        "errors": errors,
    }


@app.get("/codex")
def codex_endpoint() -> dict:
    """
    List Codex entries with full content + per-index enable state + the inbound
    `codex_refs` count per entry (Phase-4 curation warning: 0 inbound = entry
    unreachable by the primary pointer-follow path).
    """
    return {
        "indexes": codex_store.indexes(),
        "entries": codex_store.inbound_ref_counts(_inbound_ref_counts()),
    }


# ── Phase 4 — memory CRUD / curation surface ──────────────────────────────


@app.get("/memories")
def list_memories_endpoint(scope: str) -> dict:
    """
    Every memory in a scope (INCLUDING disabled ones — the UI must see them to
    re-enable). Browse view. `?scope=<name>`. An invalid scope name returns an
    empty list + a note (NOT a 500 — a bad name in the query string must degrade
    cleanly — the open_scope-validation hole that used to 500 on a spaced name).
    """
    try:
        return {"scope": scope, "memories": store.list_all(scope)}
    except ValueError as e:
        return {"scope": scope, "memories": [], "note": f"invalid scope: {e}"}


class MemEditRequest(BaseModel):
    scope: str
    id: str
    content: str


class MemMetaRequest(BaseModel):
    scope: str
    id: str
    enabled: bool | None = None
    occurred: str | None = None  # "" clears → [date unknown]; None = untouched
    codex_refs: list[str] | None = None  # [] clears the anchor; None = untouched
    title: str | None = None  # "" clears; None = untouched
    report: str | None = None  # "" clears; None = untouched
    # Gate spec (gate_on + window Y only, by design). gate_on: a mem_uid
    # sets the gate ("" clears it → ungated); gate_window: per-memory window length
    # (≥ 1, the ONLY per-memory dial); 0 CLEARS the override → inherit the global
    # (the floor's 0-clears idiom). None = untouched. The lead-in gap is fixed at 1.
    gate_on: str | None = None
    gate_window: int | None = None
    # Per-memory relevance floor. A float has no "" sentinel, so the clear rule is
    # the max() identity: 0 CLEARS the floor, (0, 1] sets it, None = untouched.
    relevance_floor: float | None = None


class MemMoveRequest(BaseModel):
    src_scope: str
    id: str
    dst_scope: str


class MemDeleteRequest(BaseModel):
    scope: str
    id: str


class OkResponse(BaseModel):
    ok: bool
    id: str | None = None
    note: str = ""


class ScopeCreateRequest(BaseModel):
    name: str


@app.post("/scope", response_model=OkResponse)
def create_scope_endpoint(req: ScopeCreateRequest) -> OkResponse:
    """
    Create an empty scope (Phase-4 UI "+ New scope" — pre-build the Phase-5
    taxonomy before adding memories). Invalid names return ok:false with the
    reason (NOT a 500). Creating an existing scope is a no-op (ok:true, noted).
    """
    name = req.name.strip()
    try:
        created = store.create_scope(name)
    except ValueError as e:
        return OkResponse(ok=False, note=str(e))
    return OkResponse(
        ok=True, id=name, note="created" if created else "already existed"
    )


class ScopeDeleteRequest(BaseModel):
    name: str


class ScopeRenameRequest(BaseModel):
    old: str
    new: str


@app.post("/scope/delete", response_model=OkResponse)
def delete_scope_endpoint(req: ScopeDeleteRequest) -> OkResponse:
    """
    Delete a scope and ALL its memories (the `rm -rf` — irreversible). The UI gates
    this with type-to-confirm; the backend just executes. Absent scope → ok:false,
    no-op (idempotent).
    """
    deleted = store.delete_scope(req.name.strip())
    return OkResponse(
        ok=deleted,
        id=req.name if deleted else None,
        note="deleted (with all memories)" if deleted else "scope not found (no-op)",
    )


@app.post("/scope/rename", response_model=OkResponse)
def rename_scope_endpoint(req: ScopeRenameRequest) -> OkResponse:
    """
    Rename a scope in place (vectors preserved, no re-embed). Rejects on collision
    (would-be merge) and invalid names with ok:false + reason (NOT a 500). Absent
    source → ok:false.
    """
    old, new = req.old.strip(), req.new.strip()
    try:
        renamed = store.rename_scope(old, new)
    except ValueError as e:
        return OkResponse(ok=False, note=str(e))
    return OkResponse(
        ok=renamed,
        id=new if renamed else None,
        note=f"renamed {old} → {new}" if renamed else f"scope '{old}' not found",
    )


class ScopeToggleRequest(BaseModel):
    name: str
    enabled: bool


@app.post("/scope/toggle", response_model=OkResponse)
def toggle_scope_endpoint(req: ScopeToggleRequest) -> OkResponse:
    """
    Per-scope recall enable toggle (the gate scopes previously lacked). Mirrors
    /codex/index-toggle: the flag is store-resident (scope_state.json sidecar,
    hot-reloaded), so recall honors it on the very next sweep with NO service
    restart. A disabled scope keeps all its memories on disk; recall just skips
    it. Absent scope → ok:false (no-op).
    """
    ok = store.set_scope_enabled(req.name.strip(), req.enabled)
    return OkResponse(
        ok=ok,
        id=req.name if ok else None,
        note=("enabled" if req.enabled else "disabled") if ok else "scope not found",
    )


@app.post("/memory/edit", response_model=OkResponse)
def memory_edit_endpoint(req: MemEditRequest) -> OkResponse:
    """
    Edit a memory's TEXT. Content is the ID (content-hash), so this RE-KEYS:
    add-new + delete-old, carrying metadata forward. Returns the NEW id.
    """
    new_id = store.edit_content(req.scope, req.id, req.content)
    if new_id is None:
        return OkResponse(ok=False, note=f"memory {req.id} not found in {req.scope}")
    # An edit re-keys (add-new + delete-old) → a new vector. Flush
    # so the edited memory is on disk, not WAL-only until restart.
    store.flush_scope(req.scope)
    return OkResponse(ok=True, id=new_id, note="re-keyed" if new_id != req.id else "unchanged")


@app.post("/memory/meta", response_model=OkResponse)
def memory_meta_endpoint(req: MemMetaRequest) -> OkResponse:
    """
    In-place metadata edit: enable toggle / event-date / anchor link / labels /
    gate spec / relevance floor (0 clears, (0,1] sets). A bad
    gate_on edge (dangling target / self-gate / cycle), an out-of-range gap/window,
    or an out-of-range floor raises ValueError → HTTP 400 (the
    store is the validation chokepoint, the endpoint surfaces it).
    """
    try:
        ok = store.update_metadata(
            req.scope,
            req.id,
            enabled=req.enabled,
            occurred=req.occurred,
            codex_refs=req.codex_refs,
            title=req.title,
            report=req.report,
            gate_on=req.gate_on,
            gate_window=req.gate_window,
            relevance_floor=req.relevance_floor,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return OkResponse(ok=ok, id=req.id if ok else None,
                      note="" if ok else f"memory {req.id} not found")


@app.post("/memory/move", response_model=OkResponse)
def memory_move_endpoint(req: MemMoveRequest) -> OkResponse:
    """Move a memory between scopes (re-embeds in the destination — not free)."""
    moved = store.move(req.src_scope, req.id, req.dst_scope)
    if moved is None:
        return OkResponse(ok=False, note=f"memory {req.id} not found in {req.src_scope}")
    # A move re-embeds into the DESTINATION → a new vector there.
    # Flush the destination so the moved memory is on disk immediately.
    store.flush_scope(req.dst_scope)
    return OkResponse(ok=True, id=moved, note=f"moved to {req.dst_scope}")


@app.post("/memory/delete", response_model=OkResponse)
def memory_delete_endpoint(req: MemDeleteRequest) -> OkResponse:
    """Delete a memory by ID."""
    ok = store.delete(req.scope, req.id)
    return OkResponse(ok=ok, id=req.id if ok else None,
                      note="" if ok else "not found (no-op)")


# ── Phase 4 — Codex CRUD / toggles ────────────────────────────────────────


class CodexEditRequest(BaseModel):
    id: str
    content: str | None = None
    keywords: list[str] | None = None
    index: str | None = None


class CodexToggleRequest(BaseModel):
    id: str
    enabled: bool


class IndexToggleRequest(BaseModel):
    index: str
    enabled: bool


class CodexDeleteRequest(BaseModel):
    id: str


class CodexSelectiveRequest(BaseModel):
    """Configure an entry's selective (AND/NOT) sweep logic."""

    id: str
    selective: bool
    secondary_keys: list[str] = []
    selective_logic: str = "AND_ANY"


@app.post("/codex/edit", response_model=OkResponse)
def codex_edit_endpoint(req: CodexEditRequest) -> OkResponse:
    """Edit a Codex entry's content / keywords / index in place (ID stable)."""
    changed = []
    if req.content is not None and codex_store.update_content(req.id, req.content):
        changed.append("content")
    if req.keywords is not None and codex_store.update_keywords(req.id, req.keywords):
        changed.append("keywords")
    if req.index is not None and codex_store.set_index(req.id, req.index):
        changed.append("index")
    if not changed:
        return OkResponse(ok=False, note=f"entry {req.id} not found or nothing to change")
    return OkResponse(ok=True, id=req.id, note=f"updated {', '.join(changed)}")


@app.post("/codex/selective", response_model=OkResponse)
def codex_selective_endpoint(req: CodexSelectiveRequest) -> OkResponse:
    """
    Set an entry's selective (AND/NOT) sweep logic. An invalid logic
    operator returns ok:false with the reason (NOT a 500); a missing entry returns
    ok:false. Validation lives in the store (the single chokepoint) — the
    endpoint just surfaces its ValueError cleanly.
    """
    try:
        ok = codex_store.set_selective(
            req.id,
            selective=req.selective,
            secondary_keys=req.secondary_keys,
            selective_logic=req.selective_logic,
        )
    except ValueError as e:
        return OkResponse(ok=False, note=str(e))
    return OkResponse(
        ok=ok,
        id=req.id if ok else None,
        note="updated selective logic" if ok else "entry not found",
    )


@app.post("/codex/toggle", response_model=OkResponse)
def codex_toggle_endpoint(req: CodexToggleRequest) -> OkResponse:
    """Per-entry enable toggle (Gate 2a)."""
    ok = codex_store.set_entry_enabled(req.id, req.enabled)
    return OkResponse(ok=ok, id=req.id if ok else None, note="" if ok else "not found")


@app.post("/codex/index-toggle", response_model=OkResponse)
def codex_index_toggle_endpoint(req: IndexToggleRequest) -> OkResponse:
    """Per-index enable toggle (Gate 2b)."""
    ok = codex_store.set_index_enabled(req.index, req.enabled)
    return OkResponse(ok=ok, id=req.index, note="")


class IndexCreateRequest(BaseModel):
    name: str


@app.post("/codex/index", response_model=OkResponse)
def codex_create_index_endpoint(req: IndexCreateRequest) -> OkResponse:
    """
    Create an empty Codex index (Phase-4 UI "+ new index" — pre-create a grouping
    before adding entries, mirroring memory scope creation). Invalid names return
    ok:false with the reason (NOT a 500). Creating an existing index is a no-op.
    """
    name = req.name.strip()
    try:
        created = codex_store.create_index(name)
    except ValueError as e:
        return OkResponse(ok=False, note=str(e))
    return OkResponse(
        ok=True, id=name, note="created" if created else "already existed"
    )


class IndexDeleteRequest(BaseModel):
    name: str


class IndexRenameRequest(BaseModel):
    old: str
    new: str


@app.post("/codex/index/delete", response_model=OkResponse)
def codex_delete_index_endpoint(req: IndexDeleteRequest) -> OkResponse:
    """
    Delete a Codex index AND every entry under it (the `rm -rf`). The UI gates this
    with type-to-confirm. Returns the child-count removed in the note. Absent index
    → ok:false (idempotent no-op).
    """
    removed = codex_store.delete_index(req.name.strip())
    if removed is None:
        return OkResponse(ok=False, note="index not found (no-op)")
    return OkResponse(
        ok=True, id=req.name, note=f"deleted (with {removed} entr{'y' if removed == 1 else 'ies'})"
    )


@app.post("/codex/index/rename", response_model=OkResponse)
def codex_rename_index_endpoint(req: IndexRenameRequest) -> OkResponse:
    """
    Rename a Codex index + re-file every child entry's index. Rejects on collision
    (would-be merge) and invalid names with ok:false + reason (NOT a 500). Absent
    source → ok:false.
    """
    old, new = req.old.strip(), req.new.strip()
    try:
        renamed = codex_store.rename_index(old, new)
    except ValueError as e:
        return OkResponse(ok=False, note=str(e))
    return OkResponse(
        ok=renamed,
        id=new if renamed else None,
        note=f"renamed {old} → {new}" if renamed else f"index '{old}' not found",
    )


@app.post("/codex/delete", response_model=OkResponse)
def codex_delete_endpoint(req: CodexDeleteRequest) -> OkResponse:
    """Delete a Codex entry (dangling memory refs degrade to no-op in recall)."""
    ok = codex_store.delete(req.id)
    return OkResponse(ok=ok, id=req.id if ok else None,
                      note="" if ok else "not found (no-op)")


# ── Phase 4 — salience inspect / override + runtime sweep toggle ───────────


class SalienceSetRequest(BaseModel):
    id: str
    salience: float  # clamped to [0,1]


@app.get("/salience")
def salience_endpoint() -> dict:
    """
    Inspect live salience (in-memory; resets at SessionStart). Only entries that
    have decayed below 1.0 are tracked — everything absent is implicitly 1.0.
    Surfaces the suppression state so it's never invisible — dice-suppression
    must stay observable.
    """
    if salience_tracker is None:
        return {"enabled": False, "tracked": {}}
    return {"enabled": True, "tracked": salience_tracker.snapshot()}


@app.post("/salience/set", response_model=OkResponse)
def salience_set_endpoint(req: SalienceSetRequest) -> OkResponse:
    """
    Manually set an entry's salience (the UI slider). Setting it to 1.0 is the
    escape hatch: force a dice-suppressed memory fully available again. No-op
    (still ok) when salience is disabled.
    """
    if salience_tracker is None:
        return OkResponse(ok=True, id=req.id, note="salience disabled — no-op")
    s = salience_tracker.set(req.id, req.salience)
    return OkResponse(ok=True, id=req.id, note=f"salience set to {s:.2f}")


class SweepToggleRequest(BaseModel):
    enabled: bool


@app.post("/sweep-toggle", response_model=OkResponse)
def sweep_toggle_endpoint(req: SweepToggleRequest) -> OkResponse:
    """
    Flip the Phase-3 lexical sweep at RUNTIME (the boot-frozen-flag prereq). The
    old RECALL_STACK_SWEEP flag was read once into frozen Config at boot; this
    setter mutates live ServiceState so a UI button flips it per click — no
    restart. Reflected immediately in the next /recall and in /health.
    """
    service_state.lexical_sweep_enabled = req.enabled
    persist_note = _persist_setting("lexical_sweep_enabled", req.enabled)
    return OkResponse(ok=True, note=f"lexical_sweep = {req.enabled}{persist_note}")


class ThresholdRequest(BaseModel):
    threshold: float  # clamped to [0,1]


class ThresholdResponse(BaseModel):
    ok: bool = True
    threshold: float
    max_distance: float
    note: str = ""


@app.post("/threshold", response_model=ThresholdResponse)
def threshold_endpoint(req: ThresholdRequest) -> ThresholdResponse:
    """
    Set the relevance threshold at RUNTIME (the calibration slider).
    Same boot-frozen-flag pattern as /sweep-toggle: relevance_threshold was read
    once into frozen Config at boot; this setter mutates live ServiceState so the
    UI slider tunes it per drag — no restart. Clamped to [0,1] (outside that range
    is meaningless: >1 → negative cutoff distance ships nothing; <0 exceeds the
    cosine ceiling, no extra effect). Reflected immediately in /recall + /health.
    """
    t = max(0.0, min(1.0, req.threshold))
    service_state.relevance_threshold = t
    persist_note = _persist_setting("relevance_threshold", t)
    return ThresholdResponse(
        threshold=t,
        max_distance=threshold_to_max_distance(t),
        note=f"relevance_threshold = {t:.2f} (cutoff distance <= {threshold_to_max_distance(t):.3f}){persist_note}",
    )


class FloorToggleRequest(BaseModel):
    enabled: bool


@app.post("/floor-toggle", response_model=OkResponse)
def floor_toggle_endpoint(req: FloorToggleRequest) -> OkResponse:
    """
    Flip the per-memory floor MODE at RUNTIME (mirrors /gate-toggle —
    the Global vs Per-Memory threshold master switch on the Controls threshold
    card). ON → a memory carrying a `relevance_floor` is judged against
    max(global, floor); OFF → every memory obeys the global threshold alone.
    Per-memory floor VALUES are metadata and survive the flip untouched (a mode
    change never erases curation — flip back on and every floor is as you left
    it). Live write-through to config.toml so the change persists. Reflected in
    the next /recall, /probe, and /health.
    """
    service_state.relevance_floor_enabled = req.enabled
    persist_note = _persist_setting("relevance_floor_enabled", req.enabled)
    return OkResponse(ok=True, note=f"relevance_floor_enabled = {req.enabled}{persist_note}")


class TopKRequest(BaseModel):
    top_k: int  # clamped to [1, 20]


class TopKResponse(BaseModel):
    ok: bool = True
    top_k: int
    note: str = ""


# The UI ceiling — past this, recall injects noise not signal (a design call).
_TOP_K_MAX = 20


@app.post("/top-k", response_model=TopKResponse)
def top_k_endpoint(req: TopKRequest) -> TopKResponse:
    """
    Set how many memories recall retrieves per scope, at RUNTIME (the Controls
    stepper). Same boot-frozen-flag-freed pattern as /threshold and /sweep-toggle:
    top_k was read once from frozen Config; this setter mutates live ServiceState so
    the stepper tunes it per click — no restart. Clamped to [1, 20] (≥1 is required
    for a meaningful query; the 20 ceiling is a noise guardrail). Reflected
    immediately in the next /recall and in /health.
    """
    k = max(1, min(_TOP_K_MAX, req.top_k))
    service_state.top_k = k
    persist_note = _persist_setting("top_k", k)
    return TopKResponse(top_k=k, note=f"top_k = {k}{persist_note}")


class MaxInputTokensRequest(BaseModel):
    max_input_tokens: int  # clamped to [_MAX_INPUT_TOKENS_MIN, _MAX_INPUT_TOKENS_MAX]


class MaxInputTokensResponse(BaseModel):
    ok: bool = True
    max_input_tokens: int
    note: str = ""


# UI bounds for the oversized-input gate. Floor 256: below that even a
# normal multi-paragraph question would be skipped (the guard would fire on real
# recall traffic, defeating itself). Ceiling 32000: well past any served embed
# `-c`; a value this high effectively disables the guard, which is a legitimate
# "turn it off" choice the operator can dial to.
_MAX_INPUT_TOKENS_MIN = 256
_MAX_INPUT_TOKENS_MAX = 32000


@app.post("/max-input-tokens", response_model=MaxInputTokensResponse)
def max_input_tokens_endpoint(req: MaxInputTokensRequest) -> MaxInputTokensResponse:
    """
    Set the oversized-input recall guard threshold at RUNTIME (the
    Controls stepper). Same boot-frozen-flag-freed pattern as /top-k and /threshold:
    max_input_tokens was read once from frozen Config; this setter mutates live
    ServiceState so the stepper tunes it per click — no restart. Clamped to
    [256, 32000] (256 floor so the guard can't fire on normal traffic; 32000 ceiling
    doubles as a soft "disable" past any embed `-c`). Reflected immediately in the
    next /recall and in /health.
    """
    m = max(_MAX_INPUT_TOKENS_MIN, min(_MAX_INPUT_TOKENS_MAX, req.max_input_tokens))
    service_state.max_input_tokens = m
    persist_note = _persist_setting("max_input_tokens", m)
    return MaxInputTokensResponse(max_input_tokens=m, note=f"max_input_tokens = {m}{persist_note}")


# ── Conditional-gate controls ───────────────────────────────────────────────


class GateToggleRequest(BaseModel):
    enabled: bool


class GateWindowRequest(BaseModel):
    gate_window: int  # global default window, turns; clamped to [1, _GATE_WINDOW_MAX]


# UI ceiling for the global default window. Past ~50 turns a "window" spans most of
# a session and the gate stops being a window at all; 50 is a generous soft cap.
_GATE_WINDOW_MAX = 50


@app.post("/gate-toggle", response_model=OkResponse)
def gate_toggle_endpoint(req: GateToggleRequest) -> OkResponse:
    """
    Flip the conditional gate at RUNTIME (mirrors /sweep-toggle). Live
    write-through: ServiceState flips per click AND the value persists to
    config.toml, so the change survives a restart (any control the operator
    touches MUST write through). Turning the gate ON when no tracker exists yet builds a
    fresh one (turn 0, no windows); turning it OFF leaves recall ungated. No
    restart — reflected in the next /recall and in /health.
    """
    global gate_tracker
    service_state.gate_enabled = req.enabled
    if req.enabled and gate_tracker is None:
        gate_tracker = GateTracker()
    persist_note = _persist_setting("gate_enabled", req.enabled)
    return OkResponse(ok=True, note=f"gate_enabled = {req.enabled}{persist_note}")


@app.post("/gate-window", response_model=OkResponse)
def gate_window_endpoint(req: GateWindowRequest) -> OkResponse:
    """
    Set the GLOBAL default gate window (turns) at RUNTIME (mirrors /threshold).
    Live write-through to config.toml. This is the default a gated memory
    inherits when its own metadata omits a per-memory `gate_window` override;
    changing it does NOT touch per-memory overrides. Clamped to [1, 50] (≥ 1 — a
    0 window could never open). Reflected in the next /recall and in /health.
    """
    w = max(1, min(_GATE_WINDOW_MAX, req.gate_window))
    service_state.gate_window = w
    persist_note = _persist_setting("gate_window", w)
    return OkResponse(ok=True, id=str(w), note=f"gate_window = {w}{persist_note}")


@app.get("/gates")
def gates_endpoint() -> dict:
    """
    Inspect the live conditional-gate state (mirrors /salience; gate
    suppression must never be invisible). Reports the master switch, the global
    default window, the current turn, every gate-memory A's last-fired turn, and
    every OPEN flatten-hold window {a_uid -> window_end}. Also resolves each gated
    memory B to its window status (open/closed + bounds) by scanning the corpus for
    `gate_on` fields — so the UI (or the assistant) can see exactly which windows
    are open and why a relevant B is currently suppressed.
    """
    base = {
        "enabled": service_state.gate_enabled,
        "default_window": service_state.gate_window,
    }
    if gate_tracker is None:
        base["note"] = "gate disabled — no tracker this session"
        return base
    snap = gate_tracker.snapshot()
    base.update(
        {
            "turn": snap["turn"],
            "last_fired": snap["last_fired"],   # {a_uid -> turn}
            "holds": gate_tracker.active_holds(),  # {a_uid -> window_end} (flatten)
        }
    )
    # Per-gated-memory window status — scan the corpus for memories carrying gate_on.
    gated: list[dict] = []
    for scope in store.list_scopes():
        for mem in store.list_all(scope):
            meta = mem["metadata"] or {}
            gate_on = meta.get("gate_on")
            if not gate_on:
                continue
            # Lead-in is fixed by design — never read per-memory; window Y is the dial.
            min_gap = DEFAULT_MIN_GAP
            window = int(meta.get("gate_window") or service_state.gate_window)
            spec = GateSpec(gate_on=gate_on, min_gap=min_gap, window=window)
            status = gate_tracker.window_status(spec)
            status.update({
                "scope": scope,
                "mem_uid": meta.get("mem_uid"),
                "dangling": store.resolve_uid(gate_on) is None,  # A deleted? surfaced loud
            })
            gated.append(status)
    base["gated_memories"] = gated
    return base


# ── Reranker controls (toggle / threshold / re-point / probe) ───────────────


class RerankToggleRequest(BaseModel):
    enabled: bool


@app.post("/rerank-toggle", response_model=OkResponse)
def rerank_toggle_endpoint(req: RerankToggleRequest) -> OkResponse:
    """
    Flip the reranker at RUNTIME (mirrors /gate-toggle). Pure-software
    switch — "call the rerank URL or don't"; it NEVER spawns/kills the server (the
    operator owns that process). Live write-through to config.toml (a UI control
    MUST persist). Turning it ON when the server is down is VALID: recall
    degrades to unreranked and /health shows the enabled-but-unreachable warning.
    Reflected in the next /recall and in /health. Default OFF.
    """
    service_state.rerank_enabled = req.enabled
    persist_note = _persist_setting("rerank_enabled", req.enabled)
    return OkResponse(ok=True, note=f"rerank_enabled = {req.enabled}{persist_note}")


class RerankThresholdRequest(BaseModel):
    threshold: float  # the keep-line; clamped to [0,1]


class RerankThresholdResponse(BaseModel):
    ok: bool = True
    threshold: float
    note: str = ""


@app.post("/rerank-threshold", response_model=RerankThresholdResponse)
def rerank_threshold_endpoint(req: RerankThresholdRequest) -> RerankThresholdResponse:
    """
    Set the reranker keep-line at RUNTIME (mirrors /threshold — the pickiness dial).
    A survivor scoring below this is dropped. Plain linear 0–1 (the bimodal score
    gap makes any line in the canyon work; no log-scale). Live write-through to
    config.toml. Clamped to [0,1] (outside is meaningless: >1 drops everything,
    <0 keeps everything). Reflected immediately in /recall + /health. Tune by eye in
    the /rerank/test Probe.
    """
    t = max(0.0, min(1.0, req.threshold))
    service_state.rerank_threshold = t
    persist_note = _persist_setting("rerank_threshold", t)
    return RerankThresholdResponse(threshold=t, note=f"rerank_threshold = {t:.3f}{persist_note}")


class RerankConfigRequest(BaseModel):
    base_url: str
    model: str = "default"
    instruct: str = ""


class RerankConfigResponse(BaseModel):
    ok: bool
    note: str = ""
    base_url: str = ""
    model: str = ""
    reachable: bool = False
    detail: str = ""


@app.post("/rerank/config", response_model=RerankConfigResponse)
def rerank_config_endpoint(req: RerankConfigRequest) -> RerankConfigResponse:
    """
    Re-point the running service at a different rerank endpoint (the Connection-tab
    Apply for the reranker). MUCH simpler than /embed/config: the embedder→reranker
    handoff is plain TEXT (no corpus to re-embed, no dimension to match, no
    destructive migration — mix-and-match across embed/rerank models is free), so
    this just rebuilds the client + persists. The instruction string (the
    task-specific `instruct`) is re-pointed here too — recall owns it, the server
    stays dumb.

    Probes the new endpoint (reachable ping) and reports it, but does NOT block on
    unreachable — a server-down re-point is allowed (the operator may configure
    before launching). Always 200; outcome rides in the body. Write-through to
    config.toml: a Connection-tab change MUST survive restart.
    """
    global rerank_client
    base = req.base_url.strip()
    if not base.startswith(("http://", "https://")):
        return RerankConfigResponse(ok=False, note=f"base_url must be http(s), got {base!r}")

    rerank_client = RerankClient(
        base_url=base,
        timeout=config.rerank_timeout,
        model=req.model.strip() or "default",
        instruct=req.instruct,
    )
    reachable, detail = rerank_client.reachable()

    # Persist the three endpoint keys in one atomic write (backup-first: a Connection-
    # tab endpoint change is the higher-risk class, like the embed swap).
    persist_note = ""
    try:
        write_keys(
            _resolve_config_path(),
            {
                "rerank_base_url": base,
                "rerank_model": rerank_client.model,
                "rerank_instruct": req.instruct,
            },
            marker="# rerank endpoint — set by the Connection tab",
        )
    except ConfigWriteError as e:
        logger.warning("could not persist rerank config to config.toml: %s", e)
        persist_note = f" (warning: live but NOT saved to config.toml — {e})"

    return RerankConfigResponse(
        ok=True,
        note=f"repointed to {base}{persist_note}",
        base_url=base,
        model=rerank_client.model,
        reachable=reachable,
        detail=detail,
    )


class RerankPingRequest(BaseModel):
    base_url: str


class RerankPingResponse(BaseModel):
    ok: bool  # is the rerank model loaded & ready at base_url? (readiness, not liveness)
    detail: str
    base_url: str


@app.post("/rerank/test-connection", response_model=RerankPingResponse)
def rerank_ping_endpoint(req: RerankPingRequest) -> RerankPingResponse:
    """
    Test a CANDIDATE rerank endpoint WITHOUT touching the running service (the
    Connection-tab "Test Connection" button — the rerank twin of /embed/test).
    Builds a THROWAWAY RerankClient against the typed URL and runs the readiness
    probe (GET /health → model_loaded), so the operator can test a server address
    BEFORE committing it via Apply. Pure read: no global mutated, no corpus touched.

    Lighter than /embed/test (which fires a real embed POST to distinguish
    embed-mode from chat-mode): rerank readiness is the model_loaded flag on the
    server's own /health, so a GET is enough — and reachable() already never raises.

    Always 200 (a down/wrong endpoint is a normal result, not a server error): the
    failure rides in ok:false + detail. This is the on-demand READINESS rung between
    the passive /health badge and the model-exercising /rerank/test score-board
    (the three health depths: liveness ≠ readiness ≠ exercise).
    """
    base = req.base_url.strip()
    if not base.startswith(("http://", "https://")):
        return RerankPingResponse(
            ok=False, detail=f"base_url must be an http(s) URL, got {base!r}", base_url=base
        )
    probe = RerankClient(base_url=base, timeout=config.rerank_timeout)
    ready, detail = probe.reachable()
    return RerankPingResponse(ok=ready, detail=detail, base_url=probe.base_url)


class RerankTestRequest(BaseModel):
    query: str
    # Optional pasted docs; when omitted, score against the REAL corpus (the live
    # recall candidates) so the Probe shows the actual separation production will see.
    documents: list[str] | None = None
    top_k: int = 8  # how many corpus memories to pull when documents is omitted


class RerankTestHit(BaseModel):
    score: float
    passes: bool  # would this survive the CURRENT live rerank_threshold?
    scope: str = ""
    content: str


class RerankTestResponse(BaseModel):
    ok: bool
    query: str
    threshold: float
    hits: list[RerankTestHit] = []
    note: str = ""


@app.post("/rerank/test", response_model=RerankTestResponse)
def rerank_test_endpoint(req: RerankTestRequest) -> RerankTestResponse:
    """
    The rerank SCORE-BOARD Probe — the threshold-tuning tool, mirroring
    /probe for the vector side. Type a message → score every candidate against it →
    show EVERY memory with its rerank score, SORTED high→low, each tagged whether it
    PASSES the current live keep-line. So the operator SEES the bimodal separation
    and picks the threshold by eye (not trial-and-error).

    Two modes:
      - documents given → score those exact strings (paste-to-test).
      - documents omitted → pull the top_k vector candidates from the real corpus
        (the actual recall shortlist) and score THOSE — the production view.

    Doubles as the reranker's real sanity canary (the only path that exercises the
    model end-to-end through recall's own client). Always 200; a server-down /
    misaligned failure rides in ok:false + note (the degrade is visible, not a 500).
    """
    threshold = service_state.rerank_threshold
    if not req.query.strip():
        return RerankTestResponse(ok=False, query=req.query, threshold=threshold,
                                  note="empty query — nothing to probe")

    # Assemble the candidate documents (+ their scope/content for display).
    if req.documents is not None:
        docs = req.documents
        meta = [{"scope": "", "content": d} for d in docs]
    else:
        try:
            hits = store.query_scopes(store.enabled_scopes(), req.query, top_k=req.top_k)
        except Exception as e:
            logger.warning("rerank probe corpus query failed: %s", e)
            return RerankTestResponse(ok=False, query=req.query, threshold=threshold,
                                      note=f"corpus query failed: {e}")
        docs = [h["content"] for h in hits]
        meta = [{"scope": h["scope"], "content": h["content"]} for h in hits]

    if not docs:
        return RerankTestResponse(ok=False, query=req.query, threshold=threshold,
                                  note="no candidate documents to score")

    try:
        scores = rerank_client.rerank(req.query, docs)
    except RerankError as e:
        return RerankTestResponse(ok=False, query=req.query, threshold=threshold,
                                  note=f"rerank failed: {e}")

    out = [
        RerankTestHit(
            score=s,
            passes=s >= threshold,
            scope=m["scope"],
            content=m["content"],
        )
        for s, m in zip(scores, meta)
    ]
    out.sort(key=lambda h: h.score, reverse=True)
    n_pass = sum(1 for h in out if h.passes)
    spread = f"top={out[0].score:.4g} bottom={out[-1].score:.4g}" if out else "—"
    return RerankTestResponse(
        ok=True, query=req.query, threshold=threshold, hits=out,
        note=f"{n_pass}/{len(out)} keep at threshold {threshold:.3f} ({spread})",
    )


# ── Chunking controls (Phase 5) ────────────────────────────────────────────
# UI ceilings: a chunk past ~2000 tok risks truncation even at the 2048 cap, and
# the preview should not be asked to render thousands of tokens per chunk. Floor
# mirrors the chunker (8).
_CHUNK_MAX_TOKENS_CEIL = 2000
_CHUNK_MAX_TOKENS_FLOOR = 8


class ChunkConfigRequest(BaseModel):
    max_tokens: int  # clamped to [8, 2000]
    overlap: int     # clamped to [0, max_tokens-1]


class ChunkConfigResponse(BaseModel):
    ok: bool = True
    max_tokens: int
    overlap: int
    note: str = ""


@app.post("/chunk-config", response_model=ChunkConfigResponse)
def chunk_config_endpoint(req: ChunkConfigRequest) -> ChunkConfigResponse:
    """
    Set the ingest-stage chunker's per-chunk token cap + forced-split overlap, at
    RUNTIME (the Controls-tab steppers). Same boot-frozen-flag-freed pattern as
    /top-k and /threshold. Clamped: max_tokens to [8, 2000] (8 = the chunker's hard
    floor, 2000 = a noise/truncation guardrail under the 2048 cap); overlap to
    [0, max_tokens-1] (overlap must stay strictly below the cap or windowing can't
    advance). Reflected in /health and used by the NEXT /chunk/preview + any ingest.
    """
    mt = max(_CHUNK_MAX_TOKENS_FLOOR, min(_CHUNK_MAX_TOKENS_CEIL, req.max_tokens))
    ov = max(0, min(mt - 1, req.overlap))
    service_state.chunk_max_tokens = mt
    service_state.chunk_overlap = ov
    # Persist BOTH keys in one atomic write (one backup, one rewrite) so config.toml
    # never holds a half-updated pair. Graceful: a failure leaves the live change
    # standing and warns loudly.
    persist_note = ""
    try:
        write_keys(_resolve_config_path(), {"chunk_max_tokens": mt, "chunk_overlap": ov}, backup=False)
    except ConfigWriteError as e:
        logger.warning("could not persist chunk-config to config.toml: %s", e)
        persist_note = f" (warning: live but NOT saved to config.toml — {e})"
    return ChunkConfigResponse(max_tokens=mt, overlap=ov, note=f"chunk cap {mt} tok, overlap {ov}{persist_note}")


class ChunkPreviewRequest(BaseModel):
    text: str
    # Optional per-call override; default to the live ServiceState knobs so the
    # preview matches what an ingest would actually produce right now.
    max_tokens: int | None = None
    overlap: int | None = None


class ChunkPreviewItem(BaseModel):
    index: int
    tokens: int
    text: str


class ChunkPreviewResponse(BaseModel):
    ok: bool = True
    count: int
    total_tokens: int
    max_tokens: int
    overlap: int
    chunks: list[ChunkPreviewItem] = []
    note: str = ""


@app.post("/chunk/preview", response_model=ChunkPreviewResponse)
def chunk_preview_endpoint(req: ChunkPreviewRequest) -> ChunkPreviewResponse:
    """
    Run the ingest-stage chunker over `text` and return the resulting chunks with
    per-chunk token counts — the Controls-tab LIVE PREVIEW (and a curation aid: paste
    a draft memory, see whether it stays atomic or splits, and where). Uses the live
    ServiceState knobs unless overridden per-call. NO mutation, NO embedding, NO
    store write — pure preview. Bad knob values are clamped (same rule as
    /chunk-config) so the preview never 500s.
    """
    mt = req.max_tokens if req.max_tokens is not None else service_state.chunk_max_tokens
    ov = req.overlap if req.overlap is not None else service_state.chunk_overlap
    mt = max(_CHUNK_MAX_TOKENS_FLOOR, min(_CHUNK_MAX_TOKENS_CEIL, mt))
    ov = max(0, min(mt - 1, ov))

    pieces = chunk_text(req.text, max_tokens=mt, overlap=ov)
    items = [
        ChunkPreviewItem(index=i, tokens=count_tokens(p), text=p)
        for i, p in enumerate(pieces)
    ]
    total = count_tokens(req.text) if req.text.strip() else 0
    atomic = len(items) <= 1
    note = (
        "atomic — stays one chunk" if atomic and items
        else "empty" if not items
        else f"{len(items)} chunks"
    )
    return ChunkPreviewResponse(
        count=len(items),
        total_tokens=total,
        max_tokens=mt,
        overlap=ov,
        chunks=items,
        note=note,
    )


class ProbeRequest(BaseModel):
    query: str
    top_k: int = 8  # show a few past the cutoff so the operator sees WHERE the line falls


class ProbeHit(BaseModel):
    distance: float
    passes: bool  # would this ship at the CURRENT live bar (including its per-memory floor)?
    scope: str
    content: str
    # The bar THIS hit was actually judged against (= max(global, floor)
    # when the floor mode is on and the memory carries one, else the global), and
    # the memory's own floor when one is set + the mode is on (None otherwise).
    # Surfaced so the operator can SEE why a hit fails under a passing global — the
    # probe must match production (the rerank score-board feeds
    # on these PASS-hits, so an inaccurate probe propagates downstream).
    effective_threshold: float = 0.0
    floor: float | None = None
    # The gate layer's verdict on this hit: "closed" means
    # production would VETO it this turn despite a vector PASS (without this,
    # /probe could say 2/2 PASS while the gate correctly shipped zero);
    # "open" = its window is open; None = ungated, or the gate master is off.
    # Accurate by construction: gate.tick() runs at the END of recall(), so between
    # messages the tracker's clock already reads as the next in-flight turn —
    # exactly the turn the next message's veto would use. `passes` stays pure
    # vector+floor truth (the rerank score-board feeds on PASS-hits).
    gate_state: str | None = None


class ProbeResponse(BaseModel):
    query: str
    threshold: float
    max_distance: float
    floor_enabled: bool = False  # is the per-memory floor mode on?
    hits: list[ProbeHit] = []
    note: str = ""


@app.post("/probe", response_model=ProbeResponse)
def probe_endpoint(req: ProbeRequest) -> ProbeResponse:
    """
    Calibration probe — the SillyTavern "see the numbers" move. Embed
    `query`, return the top-k nearest memories with their RAW cosine distances and
    whether each PASSES the current live threshold. The formatted /recall block
    hides distances; this exposes them so the operator tunes the threshold by SEEING
    where real hits and near-misses fall (not by trial-and-error guessing).

    Returns hits nearest-first, INCLUDING ones past the cutoff (so the operator sees
    the boundary), each tagged `passes` against the live bar. With the
    floor mode ON, each hit's bar is ITS OWN effective threshold (max(global,
    floor)) — exactly what production recall applies — so the probe can never
    show a PASS production would cut (and the rerank score-board, which
    reranks these PASS-hits, inherits the truth). Each hit
    also carries the gate layer's verdict (`gate_state`) so a vector PASS behind
    a closed window is never read as "would inject". Still unmodeled: the
    salience dice and the rerank keep-line (the probe card discloses both).
    Graceful: an embed/query failure returns an empty hit list with a note,
    never errors.
    """
    floor_on = service_state.relevance_floor_enabled
    if not req.query.strip():
        return ProbeResponse(
            query=req.query,
            threshold=service_state.relevance_threshold,
            max_distance=threshold_to_max_distance(service_state.relevance_threshold),
            floor_enabled=floor_on,
            note="empty query — nothing to probe",
        )
    max_dist = threshold_to_max_distance(service_state.relevance_threshold)
    try:
        hits = store.query_scopes(store.enabled_scopes(), req.query, top_k=req.top_k)  # store-resident enable gate
    except Exception as e:
        logger.warning("probe query failed: %s", e)
        return ProbeResponse(
            query=req.query,
            threshold=service_state.relevance_threshold,
            max_distance=max_dist,
            floor_enabled=floor_on,
            note=f"probe query failed: {e}",
        )
    # Consult the SAME gate the production veto uses (mirrors
    # recall()'s wiring — tracker present AND master on), through the same spec
    # resolver (per-memory window coalesce + dangling self-heal). Read-only: the
    # probe never ticks, records, or holds.
    gate = gate_tracker if service_state.gate_enabled else None
    out = []
    for h in hits[: req.top_k]:
        # The SAME resolution production recall runs (effective_threshold) — the
        # probe is only accurate if it judges each hit by the bar recall would use.
        eff = effective_threshold(h, service_state.relevance_threshold, floor_on)
        gate_state = None
        if gate is not None:
            spec = _resolve_gate_spec(h, service_state.gate_window, store)
            if spec is not None:
                gate_state = "open" if gate.is_open(spec) else "closed"
        out.append(
            ProbeHit(
                distance=h["distance"],
                passes=h["distance"] <= threshold_to_max_distance(eff),
                scope=h["scope"],
                content=h["content"],
                effective_threshold=eff,
                floor=memory_floor(h) if floor_on else None,
                gate_state=gate_state,
            )
        )
    n_pass = sum(1 for h in out if h.passes)
    n_floored = sum(1 for h in out if h.floor is not None)
    n_gate_closed = sum(1 for h in out if h.passes and h.gate_state == "closed")
    floor_note = f" ({n_floored} hit(s) carry a floor)" if (floor_on and n_floored) else ""
    gate_note = (
        f" — {n_gate_closed} PASS-hit(s) gate-closed (production would veto)"
        if n_gate_closed else ""
    )
    return ProbeResponse(
        query=req.query,
        threshold=service_state.relevance_threshold,
        max_distance=max_dist,
        floor_enabled=floor_on,
        hits=out,
        note=f"{n_pass}/{len(out)} would inject at threshold {service_state.relevance_threshold:.2f}{floor_note}{gate_note}",
    )


# ── Connection tab: embed-endpoint test + live re-point ────────────────────


class EmbedTestRequest(BaseModel):
    base_url: str
    model: str = "default"
    expected_dim: int = 1024


class EmbedTestResponse(BaseModel):
    ok: bool
    detail: str  # the readiness_check() human string (ready / dim mismatch / chat-mode / down)
    dim: int | None = None  # the dimension actually returned, when reachable
    base_url: str
    model: str


@app.post("/embed/test", response_model=EmbedTestResponse)
def embed_test_endpoint(req: EmbedTestRequest) -> EmbedTestResponse:
    """
    Test a CANDIDATE embed endpoint WITHOUT touching the running service (the
    Connection tab's Test Connection button). Builds a throwaway EmbeddingClient,
    runs the real readiness probe (a live /v1/embeddings POST — distinguishes
    embed-mode from chat-mode from wrong-dimension), and reports the result. Pure
    read: no global is mutated, no corpus is touched.

    Always 200 (a down/wrong endpoint is a normal result, not a server error): the
    failure rides in ok:false + detail.
    """
    base = req.base_url.strip()
    if not base.startswith(("http://", "https://")):
        return EmbedTestResponse(
            ok=False,
            detail=f"base_url must be an http(s) URL, got {base!r}",
            base_url=base,
            model=req.model,
        )
    probe = EmbeddingClient(
        base_url=base,
        timeout=config.embed_timeout,
        model=req.model,
        expected_dim=req.expected_dim,
    )
    ready, detail = probe.readiness_check()
    # Report the dim actually returned (even on a mismatch — it's the useful number).
    dim = probe.dimension
    return EmbedTestResponse(
        ok=ready, detail=detail, dim=dim, base_url=base, model=req.model
    )


class EmbedModelInfo(BaseModel):
    id: str
    dim: int | None = None  # embedding dimension if the server reports it (n_embd)
    n_ctx: int | None = None


class EmbedModelsResponse(BaseModel):
    ok: bool
    base_url: str
    models: list[EmbedModelInfo] = []
    note: str = ""


@app.get("/embed/models", response_model=EmbedModelsResponse)
def embed_models_endpoint(base_url: str) -> EmbedModelsResponse:
    """
    List the models a candidate endpoint serves (the Connection-tab model
    dropdown, the SillyTavern move). GETs `<base_url>/v1/models` and returns the
    normalized {id, dim, n_ctx} list so the UI can populate a dropdown and auto-fill
    the dimension from the server's reported n_embd (no hand-typing).

    Always 200: a server with no /v1/models or unreachable returns ok:false + an
    empty list + a note, so the UI falls back to manual entry cleanly (NOT a 500).
    Read-only — touches nothing.
    """
    base = base_url.strip()
    if not base.startswith(("http://", "https://")):
        return EmbedModelsResponse(ok=False, base_url=base, note="base_url must be http(s)")
    probe = EmbeddingClient(base_url=base, timeout=config.embed_timeout)
    try:
        models = probe.list_models()
    except EmbeddingError as e:
        return EmbedModelsResponse(ok=False, base_url=base, note=str(e))
    return EmbedModelsResponse(
        ok=True,
        base_url=base,
        models=[EmbedModelInfo(**m) for m in models],
        note=f"{len(models)} model(s) served" if models else "no models reported",
    )


class EmbedConfigRequest(BaseModel):
    base_url: str
    model: str
    embed_dim: int
    # Required when the swap changes the MODEL and populated scopes exist — the
    # destructive re-embed gate. The UI sends confirm=True after type-to-confirm.
    confirm: bool = False


class EmbedConfigResponse(BaseModel):
    ok: bool
    note: str
    # Outcome of an ok call: "applied" = the swap is fully live NOW (instant path);
    # "running" = a background re-embed started, poll /embed/config/progress.
    # "" on a blocked/invalid call (ok=False), except the in-flight guard which
    # reports "running" to tell the UI one is already going.
    status: str = ""
    # When ok=False AND a confirm is needed, this carries the count so the UI can
    # render "re-embed N memories across M scopes" in the confirm dialog.
    requires_confirm: bool = False
    scopes: int = 0
    memories: int = 0
    populated: int = 0
    # Echo the now-live endpoint on success (or the unchanged one on a blocked call).
    base_url: str = ""
    model: str = ""
    embed_dim: int = 0
    migrated: bool = False
    config_backup: str = ""  # path of the config.toml backup written (persist step)


def _resolve_config_path() -> str:
    """The config.toml path the loader reads (env override, else repo-root default).
    The writer must target the SAME file load_config() will read on next boot."""
    import os as _os

    from .config import _DEFAULT_CONFIG_PATH

    return _os.environ.get("RECALL_STACK_CONFIG_PATH", _DEFAULT_CONFIG_PATH)


def _persist_setting(key: str, value) -> str:
    """
    Persist ONE runtime Controls setting to config.toml so it survives a restart
    (a control that silently resets on restart is unacceptable).

    GRACEFUL: a persist failure NEVER breaks the live set — the in-memory ServiceState
    change already happened and stands; we just log and report it couldn't be saved.
    Returns a human note: "" on clean save, else a warning string the endpoint appends
    so the operator KNOWS it didn't persist (silent non-persistence is the exact
    failure mode this exists to kill — an explicit warning is the minimum).

    Writes to the SAME file load_config() reads on next boot. config.toml is the
    boot default; an explicit RECALL_STACK_* env var still outranks it on next boot
    (documented precedence) — but the normal runtime has no such env, so the saved
    value is what hydrates.
    """
    try:
        # backup=False: stepper values are clamped + trivially re-entered; backing up
        # every change just litters the config dir. Backup-first stays for the
        # destructive Connection-tab path only.
        write_keys(_resolve_config_path(), {key: value}, backup=False)
        return ""
    except ConfigWriteError as e:
        logger.warning("could not persist %s=%r to config.toml: %s", key, value, e)
        return f" (warning: change is live but could NOT be saved to config.toml — {e})"


def _finalize_embed_swap(
    candidate: "EmbeddingClient", base: str, model: str, dim: int, *, migrated: bool
) -> tuple[bool, str]:
    """
    Flip the running service onto `candidate` and persist (steps 4–5 of /embed/config).
    Shared by the synchronous path (same-model/empty-corpus) and the worker thread
    (after a migration).

    Returns (persisted, backup_path):
      - persisted=True  → config.toml is correct on disk. This covers BOTH a real
        write AND a no-op skip (write_embed_keys returns "" when the values are
        already on disk — nothing to write, nothing to back up, but the config IS
        correct). backup_path is the .bak path if one was taken, else "".
      - persisted=False → the write actually FAILED (ConfigWriteError). The live swap
        still stands; only persistence failed.

    The old contract returned just the backup path and callers inferred failure from
    "" — which conflated "no backup taken" / "no-op" with "failed" (the no-op
    guard made a successful no-op falsely report "could not save"). The bool is the
    unambiguous persist signal; the string is only the backup artifact.

    The live flip happens HERE — after any migration has fully succeeded — so a
    /recall landing mid-migration still reads the old, coherent store until the swap
    is whole. Persist failure is non-fatal (the live swap stands; an explicit note
    rides in the job/response).
    """
    global embedder, store
    embedder = candidate
    if not migrated:
        # Same-model URL swap, or empty corpus: rebuild the store fresh against the
        # new client so future opens embed via the new endpoint. (After a migration
        # reembed_all already swapped THIS store's identity in place — keep it.)
        store = MemoryStore(
            memory_dir=config.memory_dir,
            embedding_client=embedder,
            embedding_model=model,
            embedding_dim=dim,
        )
    embed_state.base_url = base
    embed_state.model = model
    embed_state.dim = dim

    try:
        backup = write_embed_keys(
            _resolve_config_path(),
            embed_base_url=base,
            embed_model=model,
            embed_dim=dim,
        )
        return True, backup  # wrote (or correctly no-op'd) — config is right on disk
    except ConfigWriteError as e:
        logger.warning("embed/config: live swap ok but persist failed: %s", e)
        return False, ""


def _reembed_worker(candidate: "EmbeddingClient", base: str, model: str, dim: int) -> None:
    """
    Background worker: runs the destructive corpus re-embed off the request
    thread, feeding progress into `reembed_job`. On success it finalizes the live
    swap + persist; on any failure the corpus is left intact on the old model (atomic
    reembed_all) and the job carries the error. The slot was already claimed by
    reembed_job.start() before this thread spawned.
    """
    try:
        result = store.reembed_all(
            candidate, model, dim, progress=reembed_job.update
        )
        persisted, backup = _finalize_embed_swap(candidate, base, model, dim, migrated=True)
        suffix = "" if persisted else " (live, but config.toml not persisted — see logs)"
        logger.info("embed/config (bg): %s", result)
        reembed_job.finish(
            f"re-embedded + repointed to {model} @ {base}"
            f" ({result['memories']} memories across {result['migrated']} scopes){suffix}"
        )
    except (EmbeddingError, ModelMismatchError, ValueError) as e:
        # Atomic: the corpus is untouched, still on the old model.
        logger.warning("embed/config (bg): re-embed failed: %s", e)
        reembed_job.fail(f"re-embed failed (corpus left intact on the old model): {e}")
    except Exception as e:  # noqa: BLE001 — a worker thread must never die silently
        logger.exception("embed/config (bg): unexpected failure")
        reembed_job.fail(f"re-embed failed unexpectedly (corpus left intact): {e}")


@app.post("/embed/config", response_model=EmbedConfigResponse)
def embed_config_endpoint(req: EmbedConfigRequest) -> EmbedConfigResponse:
    """
    Re-point the RUNNING service at a new embed endpoint/model (the Connection tab
    Apply). Sequence — fail before mutating anything:

      1. Validate + PROBE the new endpoint (real embed POST). Not ready → ok:false,
         service untouched.
      2. If the MODEL differs from the live one AND populated scopes exist, this is
         a destructive re-embed. Require confirm=True; without it, return
         requires_confirm + the corpus counts (the UI's type-to-confirm gate).
      3. Migrate: re-embed the whole corpus onto the new model ATOMICALLY (temp
         scopes → swap; a mid-migration endpoint failure rolls back, corpus intact).
         A real corpus migration runs ON A BACKGROUND THREAD — this endpoint
         returns IMMEDIATELY with status="running" and the browser polls
         GET /embed/config/progress for a live done/total bar (a
         synchronous full-corpus re-embed could outlive a browser/proxy timeout and
         look frozen). Same-model swaps (just a URL/port change) and empty-corpus
         cases stay fully synchronous (instant — no job, status="applied").
      4/5. Rebuild the live embedder + store + persist to config.toml (backup-first)
         — synchronously for the instant path, or inside the worker after a migration.

    Always 200; outcomes ride in the body. `status` ∈ {applied, running, ...}.
    """
    base = req.base_url.strip()
    model = req.model.strip()
    dim = req.embed_dim

    # ── 1. validate + probe ────────────────────────────────────────────────
    if not base.startswith(("http://", "https://")):
        return EmbedConfigResponse(ok=False, note=f"base_url must be http(s), got {base!r}")
    if not model:
        return EmbedConfigResponse(ok=False, note="model must be non-empty (it stamps the corpus guard)")
    if dim <= 0:
        return EmbedConfigResponse(ok=False, note=f"embed_dim must be positive, got {dim}")

    # Refuse a second Apply while a re-embed is in flight (single-in-flight guard).
    if reembed_job.is_running():
        return EmbedConfigResponse(
            ok=False,
            note="a corpus re-embed is already running — wait for it to finish",
            status="running",
        )

    candidate = EmbeddingClient(
        base_url=base, timeout=config.embed_timeout, model=model, expected_dim=dim
    )
    ready, detail = candidate.readiness_check()
    if not ready:
        # Endpoint not usable — do NOT touch the running service.
        return EmbedConfigResponse(ok=False, note=f"new endpoint not ready: {detail}")

    # ── 2. destructive-change gate ─────────────────────────────────────────
    model_changed = model != embed_state.model
    stats = store.corpus_stats()
    if model_changed and stats["populated"] > 0 and not req.confirm:
        return EmbedConfigResponse(
            ok=False,
            requires_confirm=True,
            note=(
                f"changing the model re-embeds {stats['memories']} memor"
                f"{'y' if stats['memories'] == 1 else 'ies'} across "
                f"{stats['populated']} populated scope"
                f"{'' if stats['populated'] == 1 else 's'} — confirm to proceed"
            ),
            scopes=stats["scopes"],
            memories=stats["memories"],
            populated=stats["populated"],
            base_url=embed_state.base_url,
            model=embed_state.model,
            embed_dim=embed_state.dim,
        )

    # ── 3a. destructive migration → BACKGROUND (return now, browser polls) ──
    if model_changed and stats["memories"] > 0:
        # Claim the slot BEFORE spawning. (Re-check under the lock — between the
        # is_running() guard above and here, nothing else can start one in a
        # single-process server, but start() is the authoritative gate.)
        if not reembed_job.start(stats["memories"], model):
            return EmbedConfigResponse(
                ok=False,
                note="a corpus re-embed is already running — wait for it to finish",
                status="running",
            )
        threading.Thread(
            target=_reembed_worker,
            args=(candidate, base, model, dim),
            name="reembed-worker",
            daemon=True,
        ).start()
        return EmbedConfigResponse(
            ok=True,
            status="running",
            note=(
                f"re-embedding {stats['memories']} memor"
                f"{'y' if stats['memories'] == 1 else 'ies'} onto {model} — "
                "poll /embed/config/progress"
            ),
            scopes=stats["scopes"],
            memories=stats["memories"],
            populated=stats["populated"],
            base_url=base,
            model=model,
            embed_dim=dim,
            migrated=True,
        )

    # ── 3b/4/5. instant path: same-model URL swap, or empty corpus ──────────
    persisted, backup = _finalize_embed_swap(candidate, base, model, dim, migrated=False)
    persist_note = "" if persisted else (
        " (warning: could not save to config.toml — change is live but not persisted)"
    )
    return EmbedConfigResponse(
        ok=True,
        status="applied",
        note=f"repointed to {model} @ {base}{persist_note}",
        scopes=stats["scopes"],
        memories=stats["memories"],
        populated=stats["populated"],
        base_url=base,
        model=model,
        embed_dim=dim,
        migrated=False,
        config_backup=backup,
    )


@app.get("/embed/config/progress")
def embed_config_progress() -> dict:
    """Live state of the in-flight (or last) corpus re-embed — the Connection-tab
    progress poll. status ∈ {idle, running, done, error}; done/total drive
    the bar; note carries the final summary or error."""
    return reembed_job.snapshot()
