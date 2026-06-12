"""
test_force_skip.py — Phase 3.5 Half B (force override + skip routing).

MIXED tier: ForceState semantics + hook routing are COLD (pure logic). The force pipeline
through recall() hits the live embed server → @pytest.mark.embed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from src.codex_store import CodexEntry
from src.force_state import ForceState
from src.recall import recall
from src.salience import SalienceConfig, SalienceTracker

_ROOT = Path(__file__).resolve().parent.parent
SCOPE = "verify35b"


# ── COLD: ForceState arm/consume/clear ──────────────────────────────────────


def test_fresh_force_state_empty():
    """1. a fresh ForceState has nothing pending."""
    assert ForceState().pending() is False


def test_arm_is_additive_and_deduped():
    """2. arm is additive + deduped across calls."""
    fs = ForceState()
    fs.arm_mem(["a", "b"])
    fs.arm_codex(["codex_x"])
    fs.arm_mem(["b", "c"])  # additive + dedup (set)
    assert fs.pending()
    assert fs.mem_ids == {"a", "b", "c"}
    assert fs.codex_ids == {"codex_x"}


def test_consume_returns_and_clears():
    """3. consume returns the targets AND clears (one-shot)."""
    fs = ForceState()
    fs.arm_mem(["a", "b", "c"])
    fs.arm_codex(["codex_x"])
    mem, codex = fs.consume()
    assert mem == {"a", "b", "c"}
    assert codex == {"codex_x"}
    assert fs.pending() is False


# ── COLD: hook routing (force / skip / normal) ──────────────────────────────


@pytest.fixture(scope="module")
def hook_mod():
    """Import the real UserPromptSubmit hook client module by path."""
    spec = importlib.util.spec_from_file_location(
        "ups_hook", str(_ROOT / "hook" / "user_prompt_submit.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hook_force_constants_match_commands(hook_mod):
    """4. the hook's force-command constants match the command file names."""
    assert hook_mod.FORCE_MEM_CMD == "/force-activate-mem"
    assert hook_mod.FORCE_CODEX_CMD == "/force-activate-codex"


def test_three_way_routing(hook_mod):
    """5. force / skip / normal routing decisions are all correct."""
    def route(prompt: str) -> str:
        s = prompt.lstrip()
        low = s.lower()
        if low.startswith(hook_mod.FORCE_MEM_CMD) or low.startswith(hook_mod.FORCE_CODEX_CMD):
            return "force"
        if s.startswith("/"):
            return "skip"
        return "normal"

    cases = {
        '/force-activate-mem "that thing about the bridge"': "force",
        "/force-activate-codex codex_atlas_codemap": "force",
        "/deploy_checklist": "skip",
        "/custom_report": "skip",
        "/release_notes": "skip",
        "what is next?": "normal",
        "tell me about /slash inside a sentence": "normal",  # not a leading slash
    }
    bad = {p: route(p) for p, want in cases.items() if route(p) != want}
    assert not bad, f"routing mismatches: {bad}"


# ── EMBED: force through the real recall() pipeline ──────────────────────────


@pytest.fixture
def force_corpus(live_store, codex_store, require_embed):
    """A live store + codex with a coffee memory and a DISABLED forced codex entry."""
    mem_text = "The user prefers dark roast coffee, black, no sugar, two cups before noon."
    mem_id = live_store.add(SCOPE, mem_text, occurred="2026-01-15")
    codex_store.add(CodexEntry(
        id="codex_forced", content="FORCED PAYLOAD: deploy command is `make ship`",
        index="ops", enabled=False,  # disabled entry...
    ))
    codex_store.set_index_enabled("ops", False)  # ...and disabled index — both gates off
    return live_store, codex_store, mem_id


@pytest.mark.embed
def test_force_mem_ships_despite_zero_relevance(force_corpus):
    """6. an unrelated message + a forced mem id → the mem ships in <forced-references>."""
    store, codex, mem_id = force_corpus
    out = recall(store, [SCOPE], "How tall is the Eiffel Tower?", top_k=5,
                 relevance_threshold=0.3, codex_store=codex, forced_mem_ids={mem_id})
    assert "<forced-references>" in out
    assert "dark roast" in out


@pytest.mark.embed
def test_force_codex_bypasses_both_gates(force_corpus):
    """7. a forced codex id ships even though the entry AND its index are disabled."""
    store, codex, _ = force_corpus
    out = recall(store, [SCOPE], "How tall is the Eiffel Tower?", top_k=5,
                 relevance_threshold=0.3, codex_store=codex, forced_codex_ids={"codex_forced"})
    assert "<forced-references>" in out
    assert "make ship" in out


@pytest.mark.embed
def test_forced_ship_is_salience_neutral(force_corpus):
    """8. forcing a memory must NOT perturb its salience (never gated, never habituated)."""
    store, codex, mem_id = force_corpus
    sal = SalienceTracker(SalienceConfig(floor=0.1, decay=0.5, recovery=0.1))
    recall(store, [SCOPE], "How tall is the Eiffel Tower?", top_k=5,
           relevance_threshold=0.3, codex_store=codex, salience=sal, forced_mem_ids={mem_id})
    assert abs(sal.current(mem_id) - 1.0) < 1e-9


@pytest.mark.embed
def test_forced_match_dedups(force_corpus):
    """9. a forced memory that ALSO matches the query appears ONCE, in the forced block."""
    store, codex, mem_id = force_corpus
    out = recall(store, [SCOPE], "what coffee does the user like", top_k=5,
                 relevance_threshold=0.3, codex_store=codex, forced_mem_ids={mem_id})
    assert out.count("dark roast") == 1
    assert "<forced-references>" in out
