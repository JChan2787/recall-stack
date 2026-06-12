"""
test_scope_gate.py — per-scope enable gate.

UNIT tier (no embed, no service): the scope_state.json sidecar round-trip via
MemoryStore — set/is_scope_enabled, enabled_scopes, default-enabled-when-absent,
cleanup on delete/rename. Throwaway temp dir per test.

ignore_cleanup_errors note: on Windows the Chroma PersistentClient keeps chroma.sqlite3
open for the process life, so tmp_path teardown can raise a spurious PermissionError
AFTER assertions pass. pytest's tmp_path tolerates this (it cleans on a later run); the
test result is the assertions, not the teardown.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.memory_store import MemoryStore


class _StubEmbed:
    """MemoryStore.__init__ wants an EmbeddingClient, but the gate methods never embed —
    create_scope only validates the name + get_or_create. This stub fails loud if the
    embed path is ever hit."""

    base_url = "http://stub"

    def embed_batch(self, inputs):  # pragma: no cover - never called by gate methods
        raise AssertionError("embed should not be called by the gate methods")


@pytest.fixture
def store(tmp_path):
    """A fresh MemoryStore with three scopes (alpha/beta/gamma), per test."""
    s = MemoryStore(memory_dir=str(tmp_path), embedding_client=_StubEmbed())
    s.create_scope("alpha")
    s.create_scope("beta")
    s.create_scope("gamma")
    return s


def test_absent_scope_defaults_enabled(store):
    """1. a scope absent from the sidecar is ENABLED; enabled_scopes lists all."""
    assert store.is_scope_enabled("alpha") is True
    assert sorted(store.enabled_scopes()) == ["alpha", "beta", "gamma"]


def test_disable_drops_from_enabled(store):
    """2. disabling one drops it from enabled_scopes; others stay."""
    assert store.set_scope_enabled("beta", False) is True
    assert store.is_scope_enabled("beta") is False
    assert sorted(store.enabled_scopes()) == ["alpha", "gamma"]


def test_sidecar_persists_to_disk(store, tmp_path):
    """3. the sidecar JSON is written to disk on a toggle."""
    store.set_scope_enabled("beta", False)
    assert (Path(tmp_path) / "scope_state.json").exists()


def test_re_enable_returns_to_set(store):
    """4. re-enabling puts a scope back in enabled_scopes."""
    store.set_scope_enabled("beta", False)
    store.set_scope_enabled("beta", True)
    assert "beta" in store.enabled_scopes()


def test_toggle_missing_scope_returns_false(store):
    """5. toggling a nonexistent scope → False, no write."""
    assert store.set_scope_enabled("does-not-exist", False) is False


def test_delete_clears_sidecar_entry(store):
    """6. delete drops the sidecar entry; a recreated same-named scope is enabled."""
    store.set_scope_enabled("gamma", False)
    store.delete_scope("gamma")
    assert "gamma" not in store._load_scope_state()
    store.create_scope("gamma")
    assert store.is_scope_enabled("gamma") is True  # no stale carry


def test_rename_carries_state(store):
    """7. rename carries the enable-state across and clears the old key."""
    store.set_scope_enabled("alpha", False)
    store.rename_scope("alpha", "alpha2")
    assert store.is_scope_enabled("alpha2") is False
    assert "alpha" not in store._load_scope_state()
