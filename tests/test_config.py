"""
test_config.py — TOML config layer + embedding portability.

UNIT tier (no embed, no service): load_config() against throwaway TOML files, asserting
precedence (env > toml > default), validate-on-load (fail loud), and the portability keys.

ENV HYGIENE: these tests manipulate RECALL_STACK_* and must NOT leak into the session
env-pin (conftest). They use monkeypatch.delenv(raising=False) to start from a clean
slate per test (auto-restored after), instead of a destructive global os.environ wipe.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.config import ConfigError, load_config

_RECALL_ENV_KEYS = (
    "RECALL_STACK_EMBED_URL", "RECALL_STACK_EMBED_TIMEOUT", "RECALL_STACK_EMBED_MODEL",
    "RECALL_STACK_EMBED_DIM", "RECALL_STACK_HOST", "RECALL_STACK_PORT",
    "RECALL_STACK_MEMORY_DIR", "RECALL_STACK_CODEX_DIR", "RECALL_STACK_CONFIG_PATH",
    "RECALL_STACK_SCOPES", "RECALL_STACK_TOP_K", "RECALL_STACK_THRESHOLD",
    "RECALL_STACK_SWEEP", "RECALL_STACK_SALIENCE", "RECALL_STACK_SALIENCE_FLOOR",
    "RECALL_STACK_SALIENCE_DECAY", "RECALL_STACK_SALIENCE_RECOVERY",
    "RECALL_STACK_CHUNK_MAX_TOKENS", "RECALL_STACK_CHUNK_OVERLAP",
    "RECALL_STACK_MAX_INPUT_TOKENS",
)


@pytest.fixture
def clean_env(monkeypatch):
    """Start each config test from NO RECALL_STACK_* env (auto-restored) without a
    destructive global os.environ wipe — this can't poison other tests."""
    for k in _RECALL_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def _write(toml_text: str) -> str:
    import os

    fd, path = tempfile.mkstemp(suffix=".toml", prefix="recallcfg_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(toml_text)
    return path


_MISSING = str(Path(tempfile.gettempdir()) / "definitely_not_here_recallstack.toml")


def test_defaults_load(clean_env):
    """1. dataclass defaults when no file + no env."""
    c = load_config(config_path=_MISSING)
    assert c.embed_dim == 1024
    assert c.embed_model == "snowflake-arctic-embed-l-v2.0"
    assert c.port == 5560


def test_toml_overrides_defaults(clean_env):
    """2. a TOML file overrides defaults."""
    p = _write('embed_dim = 768\nembed_model = "nomic-embed-text"\nport = 5599\n')
    c = load_config(config_path=p)
    assert (c.embed_dim, c.embed_model, c.port) == (768, "nomic-embed-text", 5599)


def test_env_beats_toml(clean_env):
    """3. RECALL_STACK_* env overrides a value set in the TOML."""
    p = _write('embed_dim = 768\nembed_model = "nomic-embed-text"\n')
    clean_env.setenv("RECALL_STACK_EMBED_DIM", "1536")
    clean_env.setenv("RECALL_STACK_EMBED_MODEL", "text-embedding-3-small")
    c = load_config(config_path=p)
    assert c.embed_dim == 1536
    assert c.embed_model == "text-embedding-3-small"


def test_malformed_toml_raises(clean_env):
    """4. malformed TOML → ConfigError (loud, not silently ignored)."""
    bad = _write("this is = = not valid toml [[[")
    with pytest.raises(ConfigError):
        load_config(config_path=bad)


def test_out_of_range_threshold_raises(clean_env):
    """5. out-of-range value → ConfigError that NAMES the field."""
    p = _write("relevance_threshold = 1.5\n")
    with pytest.raises(ConfigError, match="(?i)threshold"):
        load_config(config_path=p)


def test_bad_type_port_raises(clean_env):
    """6. non-int port → ConfigError."""
    p = _write('port = "not_a_number"\n')
    with pytest.raises(ConfigError):
        load_config(config_path=p)


def test_embed_dim_guard_raises(clean_env):
    """7. embed_dim <= 0 → ConfigError (portability guard)."""
    p = _write("embed_dim = 0\n")
    with pytest.raises(ConfigError, match="embed_dim"):
        load_config(config_path=p)


def test_scopes_field_retired(clean_env):
    """8. the `scopes` allow-list field is RETIRED. recall now sweeps
    store.enabled_scopes() (the per-scope enable sidecar), not a config list. Prove the
    retirement is clean: the field no longer exists, and a leftover `scopes` key in an
    old TOML (or the env var) is harmlessly IGNORED — not parsed, not validated, no raise."""
    # Field is gone from the dataclass.
    assert not hasattr(load_config(config_path=_MISSING), "scopes")

    # A stale `scopes` key in a power-user's old TOML must not break the load.
    p_stale = _write('scopes = ["project-notes", "team-docs"]\nembed_dim = 768\n')
    c = load_config(config_path=p_stale)
    assert c.embed_dim == 768  # the rest of the file still loads
    assert not hasattr(c, "scopes")  # the stale key is simply ignored

    # An empty scopes list used to be a ConfigError — now it's a no-op (not validated).
    load_config(config_path=_write("scopes = []\n"))  # must NOT raise

    # The legacy env var is likewise inert.
    clean_env.setenv("RECALL_STACK_SCOPES", "alpha,beta")
    load_config(config_path=_MISSING)  # must NOT raise or error
    clean_env.delenv("RECALL_STACK_SCOPES", raising=False)


def test_chunking_knobs_validate(clean_env):
    """9. chunking: valid pair loads; sub-floor cap + overlap>=cap each fail loud."""
    c = load_config(config_path=_write("chunk_max_tokens = 500\nchunk_overlap = 50\n"))
    assert (c.chunk_max_tokens, c.chunk_overlap) == (500, 50)

    with pytest.raises(ConfigError, match="chunk_max_tokens"):
        load_config(config_path=_write("chunk_max_tokens = 4\n"))  # below floor 8

    with pytest.raises(ConfigError, match="chunk_overlap"):
        load_config(config_path=_write("chunk_max_tokens = 100\nchunk_overlap = 100\n"))
