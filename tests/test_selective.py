"""
test_selective.py — selective (AND/NOT) Codex logic.

UNIT tier (no embed: the lexical sweep is pure string matching). Covers evaluate_selective,
CodexStore round-trip + backward-compat, set_selective, and _lexical_sweep integration.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.codex_engine import evaluate_selective
from src.codex_store import CodexEntry, CodexStore
from src.recall import _lexical_sweep

MSG = "mini conda strikes again"  # contains: mini, conda. NOT: python.


def _entry(**kw) -> CodexEntry:
    base = dict(id="e", content="payload", index="g", keywords=["mini"])
    base.update(kw)
    return CodexEntry(**base)


@pytest.mark.parametrize(
    "logic,secondary,expected",
    [
        ("AND_ANY", ["conda"], True),
        ("AND_ANY", ["python"], False),
        ("AND_ANY", ["python", "conda"], True),
        ("AND_ALL", ["conda"], True),
        ("AND_ALL", ["conda", "python"], False),
        ("NOT_ANY", ["python"], True),
        ("NOT_ANY", ["conda"], False),
        ("NOT_ALL", ["conda", "python"], True),
        ("NOT_ALL", ["conda"], False),
    ],
)
def test_operators(logic, secondary, expected):
    """1. the four operators, true + false cases (primary_matched=True throughout)."""
    e = _entry(selective=True, secondary_keys=secondary, selective_logic=logic)
    assert evaluate_selective(MSG, e, primary_matched=True) is expected


def test_non_selective_passthrough():
    """2. selective=False → primary result stands (no-op)."""
    e = _entry(selective=False, secondary_keys=["python"], selective_logic="AND_ALL")
    assert evaluate_selective(MSG, e, primary_matched=True) is True
    assert evaluate_selective(MSG, e, primary_matched=False) is False


def test_empty_secondary_keys():
    """3. selective=True but no secondaries → primary stands."""
    e = _entry(selective=True, secondary_keys=[], selective_logic="AND_ALL")
    assert evaluate_selective(MSG, e, primary_matched=True) is True


def test_unknown_logic_falls_back_to_and_any():
    """4. unknown logic → AND_ANY fallback (parity with the behavior adapted from SpindL)."""
    e = _entry(selective=True, secondary_keys=["conda"], selective_logic="BOGUS")
    assert evaluate_selective(MSG, e, primary_matched=True) is True


def test_store_round_trip(tmp_path):
    """5. add a selective entry, reload from disk, fields survive."""
    store = CodexStore(codex_dir=str(tmp_path))
    store.add(_entry(
        id="codex_sel", selective=True,
        secondary_keys=["conda", "env"], selective_logic="AND_ALL",
    ))
    re = store.get("codex_sel")
    assert re and re.selective
    assert re.secondary_keys == ["conda", "env"]
    assert re.selective_logic == "AND_ALL"


def test_backward_compat_legacy_record(tmp_path):
    """6. a raw legacy record lacking the selective fields loads as non-selective."""
    store = CodexStore(codex_dir=str(tmp_path))
    store.add(_entry(id="codex_sel"))  # materialize codex.json
    path = Path(tmp_path) / "codex.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["entries"]["legacy"] = {
        "id": "legacy", "content": "old", "index": "g",
        "enabled": True, "keywords": ["x"],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    legacy = store.get("legacy")
    assert legacy and legacy.selective is False
    assert legacy.secondary_keys == []
    assert legacy.selective_logic == "AND_ANY"


def test_set_selective_persists_and_validates(tmp_path):
    """7. set_selective persists; invalid logic raises ValueError."""
    store = CodexStore(codex_dir=str(tmp_path))
    store.add(_entry(id="codex_sel", selective=True,
                     secondary_keys=["conda"], selective_logic="AND_ALL"))
    store.set_selective("codex_sel", selective=True,
                        secondary_keys=["new"], selective_logic="NOT_ANY")
    upd = store.get("codex_sel")
    assert upd and upd.selective_logic == "NOT_ANY"
    assert upd.secondary_keys == ["new"]
    with pytest.raises(ValueError):
        store.set_selective("codex_sel", selective=True,
                            secondary_keys=[], selective_logic="XYZ")


def test_lexical_sweep_honors_selective(tmp_path):
    """8. _lexical_sweep end-to-end: AND_ALL needs the co-key; NOT_ANY excludes on it."""
    store = CodexStore(codex_dir=str(tmp_path))
    store.add(_entry(id="and_all", keywords=["mini"], selective=True,
                     secondary_keys=["conda"], selective_logic="AND_ALL"))
    store.add(_entry(id="not_any", keywords=["mini"], selective=True,
                     secondary_keys=["python"], selective_logic="NOT_ANY"))

    def swept_ids(msg):
        return {e.id for e, _kw in _lexical_sweep(msg, store)}

    assert swept_ids("just mini here") == {"not_any"}            # AND_ALL blocked
    assert swept_ids("mini conda here") == {"and_all", "not_any"}  # AND_ALL fires
    assert swept_ids("mini python here") == set()               # NOT_ANY excluded
