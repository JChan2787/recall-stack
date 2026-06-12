"""
test_config_writer.py — no-op-write backup guard.

UNIT tier (pure src module, no service, no embed): drives config_writer.write_keys
against a temp config and asserts the no-op-skip behavior + the clean-no-op contract
the embed endpoint relies on.

The bug it locks down: write_embed_keys backed up config.toml on EVERY call,
including unchanged readiness re-validations — 7 .bak files in one ingest session. The
fix skips the write AND the backup when every target value already matches disk.
"""

from __future__ import annotations

from pathlib import Path

from src.config_writer import write_keys


def _baks(d: Path) -> list[str]:
    return sorted(p.name for p in d.glob("*.bak"))


def _seed_config(d: Path) -> Path:
    cfg = d / "config.toml"
    cfg.write_text(
        "# header comment\n"
        'embed_model = "modelA"\n'
        "embed_dim = 1024\n"
        "# top_k = 5  (documented default, commented)\n",
        encoding="utf-8",
    )
    return cfg


def test_noop_makes_no_backup(tmp_path):
    """1. identical values -> no write, no backup, returns ""."""
    cfg = _seed_config(tmp_path)
    ret = write_keys(str(cfg), {"embed_model": "modelA", "embed_dim": 1024})
    assert ret == ""
    assert _baks(tmp_path) == []


def test_real_change_backs_up_once(tmp_path):
    """2. one value differs -> exactly one backup, value updated."""
    cfg = _seed_config(tmp_path)
    ret = write_keys(str(cfg), {"embed_model": "modelB", "embed_dim": 1024})
    assert ret != ""
    assert len(_baks(tmp_path)) == 1
    assert 'embed_model = "modelB"' in cfg.read_text(encoding="utf-8")


def test_partial_noop_still_writes(tmp_path):
    """3. one same + one changed -> must write + back up (not skipped)."""
    cfg = _seed_config(tmp_path)
    write_keys(str(cfg), {"embed_model": "modelB", "embed_dim": 1024})  # 1 .bak
    write_keys(str(cfg), {"embed_model": "modelB", "embed_dim": 2560})  # model same, dim changed
    assert len(_baks(tmp_path)) == 2
    assert "embed_dim = 2560" in cfg.read_text(encoding="utf-8")


def test_commented_default_not_counted_present(tmp_path):
    """4. a commented-out key is NOT treated as present -> a live key is written."""
    cfg = _seed_config(tmp_path)
    write_keys(str(cfg), {"top_k": 7})
    txt = cfg.read_text(encoding="utf-8")
    assert "top_k = 7" in txt        # live key written
    assert "# top_k = 5" in txt      # commented line untouched


def test_noop_returns_clean_without_raising(tmp_path):
    """5. a no-op completes WITHOUT raising and returns "" — the contract the embed
    endpoint keys its 'persisted' warning off (exception, not return value)."""
    cfg = _seed_config(tmp_path)
    write_keys(str(cfg), {"top_k": 7})        # now live → next call is a no-op
    ret = write_keys(str(cfg), {"top_k": 7})  # must not raise
    assert ret == ""
