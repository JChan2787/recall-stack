"""
conftest.py — shared fixtures + the env-isolation guarantee for the recall-stack suite.

THE LOAD-BEARING PART (read this before touching it)
    src/api.py builds its module-global `store` / `codex_store` / `config` AT IMPORT
    (api.py lines 38-51: `config = load_config()`, `store = MemoryStore(...)`). Those
    read RECALL_STACK_* env vars exactly once. So the throwaway dirs MUST be pinned in
    the environment BEFORE the FIRST `import src.api` anywhere in the test run — or the
    app binds the DEFAULT dirs (the LIVE corpus) and tests seed mock data into the real
    store. Standalone scripts get this for free (env lines run before the
    import). In pytest, this conftest is the equivalent: pytest imports the nearest
    conftest BEFORE collecting/importing any test module, so the env-pin at MODULE TOP
    here runs first. This is not a fixture — fixtures run too late (after collection has
    already imported the app). It is a top-level side effect, on purpose.

    The per-test isolation (a fresh corpus each test) is a separate concern, handled by
    the `tmp_corpus` / `test_client` fixtures below.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

# Make `src.*` and the standalone helper modules importable.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))  # _live_embed.py lives in scripts/


# ── THE IMPORT-TIME ENV PIN (see module docstring) ──────────────────────────
# Point every corpus/codex/config path at throwaway dirs BEFORE any test imports
# src.api. Capture the LIVE embed identity from the real config FIRST, then pin the
# app to it (env wins over config), so the app-under-test believes the same model/dim
# the real 5559 serves — required for any /embed/* assertion to line up on a swap.
from _live_embed import live_identity  # noqa: E402

_LIVE_BASE, _LIVE_MODEL, _LIVE_DIM = live_identity()

# Session-wide throwaway homes for the module-global app store. Per-test isolation
# is layered on top via fixtures; this just guarantees the GLOBAL store can never be
# the live one.
_SESS_MEM = tempfile.mkdtemp(prefix="recallstack_test_mem_")
_SESS_CODEX = tempfile.mkdtemp(prefix="recallstack_test_codex_")
_SESS_CFG = str(Path(tempfile.mkdtemp(prefix="recallstack_test_cfg_")) / "config.toml")

os.environ.setdefault("RECALL_STACK_MEMORY_DIR", _SESS_MEM)
os.environ.setdefault("RECALL_STACK_CODEX_DIR", _SESS_CODEX)
os.environ.setdefault("RECALL_STACK_CONFIG_PATH", _SESS_CFG)
# (RECALL_STACK_SCOPES is retired — recall sweeps store.enabled_scopes(), not a
# config allow-list; the env var is now inert. No longer set.)
# Pin a known oversized-input gate. 300 sits just inside the endpoint's
# [256, 32000] clamp floor, so test #2's restore-via-endpoint survives the clamp.
# Harmless to other tests: only the guard test sizes prompts against it.
os.environ.setdefault("RECALL_STACK_MAX_INPUT_TOKENS", "300")
# Pin the app to the LIVE served model/dim (env beats the throwaway config.toml).
os.environ.setdefault("RECALL_STACK_EMBED_URL", _LIVE_BASE)
os.environ.setdefault("RECALL_STACK_EMBED_MODEL", _LIVE_MODEL)
os.environ.setdefault("RECALL_STACK_EMBED_DIM", str(_LIVE_DIM))


# ── Live embed identity, surfaced as fixtures ───────────────────────────────


@pytest.fixture(scope="session")
def live_base() -> str:
    return _LIVE_BASE


@pytest.fixture(scope="session")
def live_model() -> str:
    return _LIVE_MODEL


@pytest.fixture(scope="session")
def live_dim() -> int:
    return _LIVE_DIM


@pytest.fixture(scope="session")
def wrong_dim(live_dim: int) -> int:
    """A dim guaranteed != the live one, no magic literal (mismatch-rejection tests)."""
    return live_dim + 1


# ── The embed-server gate: skip (not abort) when 5559 is down ────────────────
# Marker-coupled. A test marked @pytest.mark.embed gets this autouse-style guard via
# the `require_embed` fixture; the marker also lets `-m "not embed"` skip them whole.


@pytest.fixture(scope="session")
def _embed_ready() -> tuple[bool, str]:
    """Probe the live embed server ONCE per session (real readiness POST)."""
    from _live_embed import make_client

    try:
        client = make_client()
        ready, detail = client.readiness_check()
        return ready, detail
    except Exception as e:  # noqa: BLE001 — any failure here = "not ready"
        return False, f"{type(e).__name__}: {e}"


@pytest.fixture
def require_embed(_embed_ready):
    """Embed-tier tests depend on this; it skips the test if 5559 isn't serving."""
    ready, detail = _embed_ready
    if not ready:
        pytest.skip(f"embed server (5559) not ready: {detail}")


# ── Per-test isolation: a fresh corpus each test ────────────────────────────


@pytest.fixture
def tmp_corpus(tmp_path: Path) -> Path:
    """A throwaway corpus dir, unique per test (pytest's tmp_path). For tests that
    construct their OWN MemoryStore/CodexStore directly (the store-level + recall
    integration ports), so each test gets a clean store with no cross-test cascade."""
    return tmp_path


@pytest.fixture
def live_store(tmp_corpus: Path, require_embed):
    """A MemoryStore stamped with the LIVE model/dim, on a fresh per-test temp dir
    (model-agnostic, via the _live_embed helper). Embed-coupled."""
    from _live_embed import make_store

    mem_dir = tmp_corpus / "mem"
    mem_dir.mkdir(parents=True, exist_ok=True)
    return make_store(str(mem_dir))


@pytest.fixture
def codex_store(tmp_corpus: Path):
    """A CodexStore on a fresh per-test temp dir. No embed needed (JSON store)."""
    from src.codex_store import CodexStore

    codex_dir = tmp_corpus / "codex"
    codex_dir.mkdir(parents=True, exist_ok=True)
    return CodexStore(codex_dir=str(codex_dir))


@pytest.fixture
def api_client(require_embed):
    """
    A FastAPI TestClient with the module-global store/codex pointed at a FRESH temp
    corpus for THIS test (per-test isolation — the answer to a one-shared-mutable-store
    cascade across tests). Implemented by rebinding the app's module
    globals to new stores, then restoring them after the test.

    Embed-coupled: the api tests exercise /seed, /memory/edit etc. which embed.
    """
    import src.api as api

    # Build fresh per-test stores on throwaway dirs (live-stamped so embeds line up).
    from _live_embed import live_identity
    from src.codex_store import CodexStore
    from src.embedding_client import EmbeddingClient
    from src.memory_store import MemoryStore

    base, model, dim = live_identity()
    mem_dir = tempfile.mkdtemp(prefix="recallstack_apitest_mem_")
    codex_dir = tempfile.mkdtemp(prefix="recallstack_apitest_codex_")

    fresh_embedder = EmbeddingClient(base_url=base, timeout=30.0, model=model, expected_dim=dim)
    fresh_store = MemoryStore(
        memory_dir=mem_dir,
        embedding_client=fresh_embedder,
        embedding_model=model,
        embedding_dim=dim,
    )
    fresh_codex = CodexStore(codex_dir=codex_dir)

    # Snapshot + swap the module globals the route handlers close over.
    saved = (api.store, api.codex_store, api.embedder)
    api.store = fresh_store
    api.codex_store = fresh_codex
    api.embedder = fresh_embedder

    from fastapi.testclient import TestClient

    client = TestClient(api.app)
    try:
        yield client
    finally:
        api.store, api.codex_store, api.embedder = saved
