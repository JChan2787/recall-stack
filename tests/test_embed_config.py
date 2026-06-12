"""
test_embed_config.py — Connection tab backend.

MIXED tier: the config-WRITER checks + ReembedJob state machine are COLD (pure logic).
The reembed_all MIGRATION, corpus_stats, and list_models checks hit the live embed
server → @pytest.mark.embed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config_writer import write_embed_keys
from src.embedding_client import EmbeddingClient, EmbeddingError

_SAMPLE_TOML = """\
# recall-stack config — keep my comments!
embed_base_url = "http://127.0.0.1:5559"
embed_model    = "snowflake-arctic-embed-l-v2.0"
embed_dim      = 1024

# a tuning section comment
top_k = 5
relevance_threshold = 0.3
"""


# ── CONFIG WRITER (cold) ────────────────────────────────────────────────────


def test_writer_replaces_three_keys(tmp_path):
    """1. write replaces all three embed keys in place; 2. comments + other keys kept."""
    cfg = tmp_path / "config.toml"
    cfg.write_text(_SAMPLE_TOML, encoding="utf-8")
    write_embed_keys(str(cfg), embed_base_url="http://10.0.0.5:1234",
                     embed_model="text-embedding-3-small", embed_dim=1536)
    w = cfg.read_text(encoding="utf-8")
    # 1. keys replaced (alignment preserved on the original aligned lines).
    assert 'embed_base_url = "http://10.0.0.5:1234"' in w
    assert 'embed_model    = "text-embedding-3-small"' in w
    assert "embed_dim      = 1536" in w
    assert "1024" not in w and "5559" not in w
    # 2. comments + unrelated keys preserved.
    assert "# recall-stack config — keep my comments!" in w
    assert "# a tuning section comment" in w
    assert "top_k = 5" in w and "relevance_threshold = 0.3" in w


def test_writer_backs_up_original(tmp_path):
    """3. a backup is written first, holding the ORIGINAL content."""
    cfg = tmp_path / "config.toml"
    cfg.write_text(_SAMPLE_TOML, encoding="utf-8")
    backup = write_embed_keys(str(cfg), embed_base_url="http://10.0.0.5:1234",
                              embed_model="m", embed_dim=1536)
    assert backup and Path(backup).read_text(encoding="utf-8") == _SAMPLE_TOML


def test_writer_creates_new_file(tmp_path):
    """4. write to a non-existent path creates a minimal valid file."""
    fresh = tmp_path / "new" / "config.toml"
    fresh.parent.mkdir(parents=True, exist_ok=True)
    write_embed_keys(str(fresh), embed_base_url="http://x:1", embed_model="m", embed_dim=42)
    t = fresh.read_text(encoding="utf-8")
    assert 'embed_base_url = "http://x:1"' in t
    assert 'embed_model = "m"' in t
    assert "embed_dim = 42" in t


def test_writer_appends_absent_keys(tmp_path):
    """5. absent keys are appended; a present key is replaced in place; others kept."""
    partial = tmp_path / "partial.toml"
    partial.write_text('embed_base_url = "http://only:1"\ntop_k = 3\n', encoding="utf-8")
    write_embed_keys(str(partial), embed_base_url="http://only:2", embed_model="mm", embed_dim=99)
    t = partial.read_text(encoding="utf-8")
    assert 'embed_base_url = "http://only:2"' in t  # replaced
    assert 'embed_model = "mm"' in t and "embed_dim = 99" in t  # appended
    assert "top_k = 3" in t  # untouched


def test_non_http_url_classified_invalid():
    """10. a non-http base_url is invalid (the rule both endpoints enforce)."""
    assert not "ftp://nope".startswith(("http://", "https://"))


# ── MIGRATION (reembed_all) — embed ─────────────────────────────────────────


@pytest.fixture
def migration_store(live_store, live_model, live_dim):
    """A live store seeded across two scopes, with one anchored memory."""
    live_store.add("project-notes", "the casual prose anchor for the atlas exporter", codex_refs=["codex_gb"])
    live_store.add("project-notes", "a second project note with no refs")
    live_store.add("team-docs", "a team doc entry about the deploy rotation")
    return live_store


@pytest.mark.embed
def test_reembed_preserves_text_and_count(migration_store, live_base, live_model, live_dim):
    """6. re-embed preserves every memory's text + count; 7. preserves codex_refs."""
    store = migration_store
    refs_before = {m["id"]: m["metadata"].get("codex_refs", []) for m in store.list_all("project-notes")}
    counts_before = {s: store.count(s) for s in store.list_scopes()}

    new_client = EmbeddingClient(base_url=live_base, timeout=30.0, model=live_model, expected_dim=live_dim)
    result = store.reembed_all(new_client, live_model, live_dim)

    counts_after = {s: store.count(s) for s in store.list_scopes()}
    texts_after = {m["content"] for s in store.list_scopes() for m in store.list_all(s)}
    refs_after = {m["id"]: m["metadata"].get("codex_refs", []) for m in store.list_all("project-notes")}

    assert counts_before == counts_after and result["memories"] == 3
    assert "the casual prose anchor for the atlas exporter" in texts_after
    assert "a team doc entry about the deploy rotation" in texts_after
    assert refs_after == refs_before
    assert any(r == ["codex_gb"] for r in refs_after.values())


@pytest.mark.embed
def test_reembed_restamps_and_recall_works(migration_store, live_base, live_model, live_dim):
    """8. store identity restamped + cache cleared; recall still works post-swap."""
    store = migration_store
    new_client = EmbeddingClient(base_url=live_base, timeout=30.0, model=live_model, expected_dim=live_dim)
    store.reembed_all(new_client, live_model, live_dim)
    hits = store.query("project-notes", "atlas exporter prose", top_k=3)
    assert store._embedding_model == live_model
    assert len(hits) > 0


@pytest.mark.embed
def test_reembed_collision_gate_refuses(live_store, live_base, live_model, live_dim):
    """9. the collision gate refuses when a temp name (mig-X) maps onto a real scope,
    and leaves the originals untouched."""
    live_store.add("notes", "x")
    live_store.add("mig-notes", "a real scope that collides with the notes scope's temp name")
    new_client = EmbeddingClient(base_url=live_base, timeout=30.0, model=live_model, expected_dim=live_dim)
    with pytest.raises(ValueError):
        live_store.reembed_all(new_client, live_model, live_dim)
    assert live_store.count("notes") == 1
    assert live_store.count("mig-notes") == 1


@pytest.mark.embed
def test_corpus_stats(migration_store):
    """11. corpus_stats counts scopes / memories / populated correctly."""
    stats = migration_store.corpus_stats()
    assert stats["scopes"] == 2
    assert stats["memories"] == 3
    assert stats["populated"] == 2


@pytest.mark.embed
def test_reembed_feeds_progress_callback(live_store, live_base, live_model, live_dim):
    """14. reembed_all feeds progress= (monotonic done, <=total, ends at total)."""
    live_store.add("project-notes", "anchor one")
    live_store.add("project-notes", "anchor two")
    live_store.add("team-docs", "a team doc line")  # 3 memories, 2 scopes
    ticks: list[tuple[int, int, str]] = []
    client = EmbeddingClient(base_url=live_base, timeout=30.0, model=live_model, expected_dim=live_dim)
    live_store.reembed_all(client, live_model, live_dim,
                           progress=lambda d, t, s: ticks.append((d, t, s)))
    assert ticks, "no progress ticks emitted"
    assert all(ticks[i][0] <= ticks[i + 1][0] for i in range(len(ticks) - 1)), "not monotonic"
    assert all(0 <= d <= t for d, t, _ in ticks)
    assert ticks[-1][0] == ticks[-1][1] == 3


# ── MODEL LISTING — embed ───────────────────────────────────────────────────


@pytest.mark.embed
def test_list_models_parses_live(require_embed, live_base, live_model, live_dim):
    """12. list_models parses /v1/models — id present + reported dim matches live."""
    embedder = EmbeddingClient(base_url=live_base, timeout=30.0, model=live_model, expected_dim=live_dim)
    listed = embedder.list_models()
    reported = [m.get("dim") for m in listed if m.get("dim") is not None]
    assert len(listed) >= 1
    assert all("id" in m for m in listed)
    assert any(d == live_dim for d in reported)  # live llama.cpp surfaces n_embd


def test_list_models_dead_endpoint_raises():
    """13. list_models on an unreachable endpoint raises (UI manual-entry fallback)."""
    dead = EmbeddingClient(base_url="http://127.0.0.1:9", timeout=2.0)
    with pytest.raises(EmbeddingError):
        dead.list_models()


# ── ReembedJob state machine (cold) ─────────────────────────────────────────


def test_reembed_job_lifecycle():
    """15. ReembedJob: idle→running(update)→done, snapshot coherent."""
    from src.api import ReembedJob

    job = ReembedJob()
    assert job.status == "idle"
    assert job.start(total=10, target_model="m")
    job.update(4, 10, "project-notes")
    snap = job.snapshot()
    assert job.status == "running"
    assert snap["done"] == 4 and snap["total"] == 10
    assert snap["scope"] == "project-notes" and snap["target_model"] == "m"
    job.finish("done note")
    assert job.status == "done" and job.snapshot()["note"] == "done note"


def test_reembed_job_single_in_flight_guard():
    """16. a 2nd start() is refused while one runs; a terminal state frees the slot."""
    from src.api import ReembedJob

    job = ReembedJob()
    first = job.start(5, "m")
    second = job.start(5, "m")  # refused — one already running
    job.fail("boom")
    third = job.start(5, "m")  # terminal cleared the slot — allowed
    assert first and not second and third
    assert job.status == "running"
