"""
test_groups.py — group (scope / index) management.

MIXED tier: SCOPE ops materialize Chroma collections via the live-stamped store →
@pytest.mark.embed. INDEX ops are pure JSON (CodexStore) → cold, unmarked.

The scope checks are inherently sequential (delete alpha → reuse alpha → rename
beta→gamma → collide → edges), so they share ONE store via an ordered class,
isolated from every other test by the fixture.
"""

from __future__ import annotations

import pytest

from src.codex_store import CodexEntry, CodexStore


# ── SCOPE (Chroma collection) — embed, sequential ───────────────────────────


@pytest.mark.embed
class TestScopeGroups:
    @pytest.fixture(autouse=True)
    def _store(self, live_store):
        """One live store for the ordered scope flow; seeded once."""
        self.store = live_store
        self.store.add("alpha", "first memory in alpha")
        self.store.add("alpha", "second memory in alpha")
        self.store.add("beta", "lonely memory in beta")

    def test_01_delete_scope_drops_children(self):
        deleted = self.store.delete_scope("alpha")
        assert deleted
        assert "alpha" not in self.store.list_scopes()
        assert "beta" in self.store.list_scopes()  # sibling survives

    def test_02_delete_absent_returns_false(self):
        assert self.store.delete_scope("ghost") is False

    def test_03_reused_name_is_fresh_empty(self):
        self.store.delete_scope("alpha")
        self.store.create_scope("alpha")
        assert self.store.count("alpha") == 0  # cache evicted → fresh

    def test_04_rename_preserves_vectors(self):
        before = self.store.count("beta")
        content_before = [m["content"] for m in self.store.list_all("beta")]
        self.store.rename_scope("beta", "gamma")
        assert "beta" not in self.store.list_scopes()
        assert "gamma" in self.store.list_scopes()
        assert before == self.store.count("gamma") == 1
        assert content_before == [m["content"] for m in self.store.list_all("gamma")]

    def test_05_rename_onto_existing_raises(self):
        self.store.rename_scope("beta", "gamma")  # set up gamma
        with pytest.raises(ValueError):
            self.store.rename_scope("gamma", "alpha")  # alpha exists
        assert "gamma" in self.store.list_scopes()  # unchanged after refusal

    def test_06_rename_edge_cases(self):
        assert self.store.rename_scope("nope", "whatever") is False  # absent source
        assert self.store.rename_scope("alpha", "alpha") is True  # old==new no-op


# ── INDEX (JSON key) — cold, no embed ───────────────────────────────────────


@pytest.fixture
def codex(tmp_path):
    c = CodexStore(codex_dir=str(tmp_path))
    c.add(CodexEntry(id="a1", content="A one", index="groupA"))
    c.add(CodexEntry(id="a2", content="A two", index="groupA"))
    c.add(CodexEntry(id="b1", content="B one", index="groupB"))
    c.set_index_enabled("groupB", False)  # to prove rename carries enabled state
    return c


def test_delete_index_drops_children(codex):
    """7. delete_index drops the index + every child, returns the count."""
    removed = codex.delete_index("groupA")
    ids_after = {e.id for e in codex.all_entries()}
    assert removed == 2
    assert "groupA" not in codex.indexes()
    assert ids_after == {"b1"}


def test_delete_index_is_surgical(codex):
    """8. delete_index leaves other indexes + their entries untouched."""
    codex.delete_index("groupA")
    assert "groupB" in codex.indexes()
    assert codex.get("b1") is not None


def test_delete_index_absent_returns_none(codex):
    """9. delete_index on an absent index → None (idempotent)."""
    assert codex.delete_index("ghost") is None


def test_rename_index_refiles_and_carries_state(codex):
    """10. rename_index relabels + re-files children + carries the enabled state."""
    renamed = codex.rename_index("groupB", "groupC")
    b1 = codex.get("b1")
    meta = codex.indexes()
    assert renamed
    assert "groupB" not in meta and "groupC" in meta
    assert b1 is not None and b1.index == "groupC"
    assert meta["groupC"]["enabled"] is False  # carried the gated-off state


def test_rename_index_onto_existing_raises(codex):
    """11. rename_index onto an existing name → ValueError (no merge)."""
    codex.rename_index("groupB", "groupC")
    codex.add(CodexEntry(id="d1", content="D one", index="groupD"))
    with pytest.raises(ValueError):
        codex.rename_index("groupC", "groupD")
    assert "groupC" in codex.indexes()


def test_rename_index_edge_cases(codex):
    """12. rename_index absent source → False; old==new → True no-op."""
    codex.rename_index("groupB", "groupC")
    assert codex.rename_index("nope", "freshname") is False
    assert codex.rename_index("groupC", "groupC") is True
