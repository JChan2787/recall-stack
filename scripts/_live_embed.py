"""
_live_embed.py — model-AGNOSTIC embed setup for the verify_* scripts.

WHY THIS EXISTS
    The verify_* scripts originally hard-coded the embedding dimension (1024) and
    model name ("snowflake-arctic-embed-l-v2.0") in two places:
    (1) the readiness-gate EmbeddingClient (default expected_dim=1024), and (2) the
    in-body assertions ("good dim == 1024", "wrong dim = 99", "arctic name persisted").
    After a swap to Qwen3-Embedding-4B (dim 2560) every one of those aborted or
    would have asserted a stale literal. A literal is a swap away from breaking AGAIN.

    The fix is the same portability principle the whole Connection-tab design rests on:
    NEVER bake in a model's identity — read it from the live source of truth. That
    source is `config.toml` (what the running service itself loads), surfaced here via
    `load_config()`. A test then asserts against the LIVE dim/model, so it passes for
    arctic, Qwen3, or whatever is configured next, with zero edits.

PRIMITIVES
    live_identity()          -> (base_url, model, dim) from config.toml (the truth).
    make_client()            -> an EmbeddingClient whose expected_dim MATCHES the live
                                model, so readiness_check() passes against whatever is
                                loaded — not a hard-coded 1024.
    make_store(mem_dir, ...)  -> a MemoryStore stamped with the live model/dim, so
                                scopes it creates carry the correct identity.
    require_ready()          -> probe + abort-helper: returns (client, base, model, dim)
                                or raises SystemExit(2) with the same [ABORT] message
                                the scripts already print. The dim it returns is the
                                LIVE served dim (probed), authoritative over config if
                                they ever disagree.
    wrong_dim(live_dim)      -> a dim guaranteed != the live one (for "reject mismatch"
                                tests) without a magic number.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.embedding_client import EmbeddingClient  # noqa: E402
from src.memory_store import MemoryStore  # noqa: E402


def live_identity() -> tuple[str, str, int]:
    """(base_url, model, dim) the running service is configured for — config.toml is
    the source of truth (env override respected, same precedence as the service)."""
    cfg = load_config()
    return cfg.embed_base_url, cfg.embed_model, cfg.embed_dim


def make_client(timeout: float = 30.0) -> EmbeddingClient:
    """An EmbeddingClient whose expected_dim matches the LIVE configured model, so
    readiness_check() adapts to whatever is loaded instead of asserting 1024."""
    base, model, dim = live_identity()
    return EmbeddingClient(base_url=base, timeout=timeout, model=model, expected_dim=dim)


def make_store(memory_dir: str, timeout: float = 30.0) -> MemoryStore:
    """A MemoryStore stamped with the LIVE model/dim (so created scopes carry the
    correct identity and the mixing-guard agrees with the served vectors)."""
    base, model, dim = live_identity()
    client = EmbeddingClient(base_url=base, timeout=timeout, model=model, expected_dim=dim)
    return MemoryStore(
        memory_dir=memory_dir,
        embedding_client=client,
        embedding_model=model,
        embedding_dim=dim,
    )


def require_ready(timeout: float = 30.0) -> tuple[EmbeddingClient, str, str, int]:
    """
    Readiness gate for a script's main(): build the live-identity client, run the real
    readiness probe, and either return (client, base_url, model, live_dim) or exit(2)
    with the standard [ABORT] line. `live_dim` is the dimension the server ACTUALLY
    returned (probed) — authoritative; if it ever differs from config that's itself the
    failure the readiness check reports.
    """
    base, model, dim = live_identity()
    client = EmbeddingClient(base_url=base, timeout=timeout, model=model, expected_dim=dim)
    ready, detail = client.readiness_check()
    if not ready:
        print(f"[ABORT] embed server not ready: {detail}")
        raise SystemExit(2)
    live_dim = client.dimension or dim  # the probed truth; falls back to config dim
    return client, base, model, live_dim


def wrong_dim(live_dim: int) -> int:
    """A dimension guaranteed to differ from the live one (for mismatch-rejection
    tests), without a magic literal. +1 is always wrong, for any model."""
    return live_dim + 1
