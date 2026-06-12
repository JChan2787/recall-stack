"""
test_salience.py — Phase 3.5 Half A (salience decay anti-clutter).

MIXED tier: the deterministic + seeded-dice tests are COLD (pure SalienceTracker, no
embed). The recall-integration tests hit the live embed server → marked @pytest.mark.embed.
"""

from __future__ import annotations

import random

import pytest

from src.codex_store import CodexEntry
from src.recall import recall
from src.salience import SalienceConfig, SalienceTracker

SCOPE = "verify35"


def _cfg() -> SalienceConfig:
    return SalienceConfig(floor=0.1, decay=0.5, recovery=0.1)


# ── COLD: deterministic (no dice) ───────────────────────────────────────────


def test_first_fire_ships_and_drops_to_floor():
    """1. first fire is a deterministic ship that drops salience to the floor."""
    t = SalienceTracker(_cfg())
    assert t.gate("m1") is True
    assert abs(t.current("m1") - 0.1) < 1e-9


def test_recovery_climbs_per_tick():
    """2. recovery adds `recovery` per tick (0.1 -> 0.3 after two ticks)."""
    t = SalienceTracker(_cfg())
    t.gate("m1")  # -> 0.1
    t.recover_tick()  # -> 0.2
    t.recover_tick()  # -> 0.3
    assert abs(t.current("m1") - 0.3) < 1e-9


def test_recovery_caps_at_one():
    """3. recovery never exceeds 1.0."""
    t = SalienceTracker(_cfg())
    t.gate("m1")
    for _ in range(50):
        t.recover_tick()
    assert abs(t.current("m1") - 1.0) < 1e-9


def test_unseen_reads_full_salience():
    """4. an entry never seen reads full salience (1.0)."""
    t = SalienceTracker(_cfg())
    assert abs(t.current("never_seen") - 1.0) < 1e-9


# ── COLD: seeded dice (reproducible Bernoulli) ──────────────────────────────


def test_seeded_dice_reproducible():
    """5. with a fixed seed, the re-fire sequence is reproducible."""
    random.seed(1234)
    t = SalienceTracker(_cfg())
    t.gate("m1")
    seq1 = [t.gate("m1") for _ in range(20)]

    random.seed(1234)
    t2 = SalienceTracker(_cfg())
    t2.gate("m1")
    seq2 = [t2.gate("m1") for _ in range(20)]

    assert seq1 == seq2


def test_anti_clutter_majority_suppressed():
    """6. at floor (0.1), the majority of re-fires suppress (anti-clutter property)."""
    random.seed(1234)
    t = SalienceTracker(_cfg())
    t.gate("m1")
    seq = [t.gate("m1") for _ in range(20)]
    assert seq.count(False) >= 15, f"only {seq.count(False)}/20 suppressed at floor 0.1"


def test_first_fire_deterministic_under_any_seed():
    """7. Trap 2: first-fire always ships regardless of the seed."""
    random.seed(9999)
    t = SalienceTracker(_cfg())
    assert t.gate("fresh") is True


# ── FLATTEN hold (airtight 0, survives recovery) ─────────────────────────────


def test_held_never_ships():
    """A held entry returns False from gate() even after a first-fire would normally
    ship — the hold muzzles it."""
    random.seed(1)
    t = SalienceTracker(_cfg())
    t.hold("A")
    assert t.is_held("A") is True
    for _ in range(20):
        assert t.gate("A") is False, "a held entry shipped"


def test_held_does_not_recover():
    """The whole point of the hold: recover_tick does NOT climb a held entry off 0.
    (A plain floor-decayed entry WOULD recover — the contrast is the airtight-ness.)"""
    t = SalienceTracker(_cfg())
    t.hold("A")
    for _ in range(20):
        t.recover_tick()
    assert t.current("A") == 0.0, "a held entry leaked above 0 via recovery"


def test_release_resumes_recovery_from_zero():
    """After release, the entry stays at 0 but recovers normally and can ship again."""
    t = SalienceTracker(_cfg())
    t.hold("A")
    t.recover_tick()  # held → no climb
    assert t.current("A") == 0.0
    t.release("A")
    assert t.is_held("A") is False
    t.recover_tick()  # now climbs by recovery (0.1)
    assert t.current("A") == pytest.approx(0.1)


def test_release_idempotent_and_unheld_noop():
    t = SalienceTracker(_cfg())
    t.release("never-held")  # no-op, no error
    assert t.is_held("never-held") is False


def test_hold_does_not_consume_first_fire():
    """A held entry that never fired keeps its first-fire for after release."""
    random.seed(2)
    t = SalienceTracker(_cfg())
    t.hold("A")
    assert t.gate("A") is False  # muzzled
    t.release("A")
    assert t.gate("A") is True, "first-fire was spent while held (it should survive)"


# ── EMBED: salience through the real recall() pipeline ──────────────────────


@pytest.fixture
def seeded_recall(live_store, codex_store, require_embed):
    """A live store + codex seeded with one anchored memory, for the recall tests."""
    anchor = (
        "In the atlas billing add-on there is a table of opaque account codes mapped "
        "to actual customer names; we mapped them by hand."
    )
    codex_id = "codex_atlas_codemap"
    live_store.add(SCOPE, anchor, occurred="2026-04-12", codex_refs=[codex_id])
    codex_store.add(CodexEntry(id=codex_id, content="read code_map.md", index="atlas-ops"))
    query = "that account code mapping for atlas billing"
    return live_store, codex_store, query


@pytest.mark.embed
def test_first_recall_ships_payload_no_notice(seeded_recall):
    """8. first recall ships the memory + linked payload, no suppression notice (nothing suppressed)."""
    store, codex, query = seeded_recall
    out = recall(store, [SCOPE], query, top_k=5, relevance_threshold=0.3,
                 codex_store=codex, salience=SalienceTracker(_cfg()))
    assert "account codes" in out
    assert "code_map.md" in out
    assert "sampled view" not in out  # no suppression notice


@pytest.mark.embed
def test_suppression_emits_notice_line(seeded_recall):
    """9. when a memory is suppressed BUT another still ships, the suppression notice appears
    (the surviving <memories> list is explicitly flagged as partial).

    The suppression notice is gated on a NON-EMPTY <memories> block —
    it's the "this list is partial" note, so it needs a list to be partial of. This
    test therefore seeds a SECOND matching memory that survives when the anchor is
    dice-suppressed, so the block is non-empty and the note correctly fires. (The
    empty-block case — suppression with nothing surviving — is covered by the gate
    tests asserting NO suppression notice; this is the other half: something survives → note.)"""
    store, codex, query = seeded_recall
    # A second, distinct memory on the same topic so the query matches both — when the
    # anchor is suppressed, this one survives → <memories> is non-empty → note fires.
    store.add(SCOPE,
              "The account-code mapping for atlas billing was verified against the "
              "vendor export twice before we trusted it.",
              occurred="2026-04-13")
    random.seed(42)
    sal = SalienceTracker(_cfg())
    recall(store, [SCOPE], query, top_k=5, relevance_threshold=0.3,
           codex_store=codex, salience=sal)  # first-fire ships → drops to floor

    for _ in range(30):
        out = recall(store, [SCOPE], query, top_k=5, relevance_threshold=0.3,
                     codex_store=codex, salience=sal)
        # The anchor ("account codes ... mapped ... by hand") suppressed this turn,
        # but the second memory still ships → a non-empty, honestly-partial block.
        if "mapped them by hand" not in out and "<memories>" in out:
            assert "sampled view" in out, (
                "suppression with a surviving memory but NO suppression notice (suppression-notice guard broken)"
            )
            return
    pytest.fail("could not observe a partial-block suppression in 30 re-asks (dice never suppressed?)")


@pytest.mark.embed
def test_codex_ships_with_zero_memories_no_notice_line(seeded_recall):
    """The Codex-only case, called out explicitly in the design. Codex can
    ship with ZERO vector memories (a forced /force-activate-codex, or the lexical sweep
    toggle activating a lorebook entry). Even when salience ALSO suppressed the memory
    this turn, the suppression notice must NOT fire — it's the "this MEMORY list is partial"
    note, and there is no memory list. The Codex block carries its OWN honest frame
    ("exact entries" / "matched a token"); the memory suppression notice is not a Codex concern.

    Construct: suppress the lone anchor memory (salience 0 → no <memories>), and FORCE
    the Codex entry so a forced block ships. Result: a populated block (Codex), zero
    memories, and NO suppression notice."""
    store, codex, query = seeded_recall
    sal = SalienceTracker(SalienceConfig(floor=0.0, decay=0.0, recovery=0.0))
    # Populate the tracker, then pin the anchor to 0 so its dice always fails (the
    # memory is suppressed every turn → suppressed_any True, <memories> empty).
    recall(store, [SCOPE], query, top_k=5, relevance_threshold=0.3,
           codex_store=codex, salience=sal)
    for mid in list(sal.snapshot().keys()):
        sal.set(mid, 0.0)

    out = recall(store, [SCOPE], query, top_k=5, relevance_threshold=0.3,
                 codex_store=codex, salience=sal,
                 forced_codex_ids={"codex_atlas_codemap"})

    assert "<memories>" not in out, "the suppressed anchor should leave NO <memories> block"
    assert "code_map.md" in out, "the FORCED Codex entry must still ship (zero-memory Codex case)"
    assert "sampled view" not in out, (
        "suppression notice fired on a Codex-only turn with zero memories — by design the "
        "memory suppression notice is not a Codex concern"
    )


@pytest.mark.embed
def test_suppressed_anchor_never_orphans_payload(seeded_recall):
    """10. ordering invariant: a suppressed anchor drops its linked payload with it (no orphan)."""
    store, codex, query = seeded_recall
    random.seed(7)
    sal = SalienceTracker(_cfg())
    recall(store, [SCOPE], query, top_k=5, relevance_threshold=0.3,
           codex_store=codex, salience=sal)  # first-fire

    for _ in range(30):
        out = recall(store, [SCOPE], query, top_k=5, relevance_threshold=0.3,
                     codex_store=codex, salience=sal)
        # ORPHAN = payload present while its anchor memory is gone.
        assert not ("account codes" not in out and "code_map.md" in out), \
            "ORPHAN: linked payload shipped while its anchor memory was suppressed"


# ── COLD: the roll/commit split ──────────────────────────────────────────────
# "Got tired" == "the memory actually reached context": roll() decides without
# mutating; commit_ship() pays at the actual ship line. gate() must stay the
# byte-identical one-shot composition (the Codex path still uses it).


def test_roll_is_pure_first_fire_not_consumed():
    """6. roll() on a fresh entry is True (deterministic first-fire) but consumes
    NOTHING — repeated rolls stay True, salience stays 1.0, and the eventual
    commit_ship is what pays the first-fire price."""
    t = SalienceTracker(_cfg())
    assert t.roll("m1") is True
    assert t.roll("m1") is True, "an uncommitted first-fire roll consumed the guard"
    assert abs(t.current("m1") - 1.0) < 1e-9, "roll() habituated without a ship"
    assert t.snapshot() == {}, "roll() left tracked state behind"
    t.commit_ship("m1")
    assert abs(t.current("m1") - 0.1) < 1e-9, "commit_ship should pay the first-fire drop"


def test_roll_does_not_habituate_refires():
    """7. a re-fire roll reads the dice but never habituates — only commit does."""
    t = SalienceTracker(_cfg())
    t.set("m1", 0.8)  # marks fired; next rolls are dice against 0.8
    random.seed(7)
    for _ in range(10):
        t.roll("m1")
    assert abs(t.current("m1") - 0.8) < 1e-9, "roll() habituated a re-fire without a ship"
    t.commit_ship("m1")
    assert abs(t.current("m1") - 0.4) < 1e-9, "commit_ship should habituate 0.8 -> 0.4"


def test_roll_respects_hold():
    """8. a flatten-held entry never rolls True (the airtight 0)."""
    t = SalienceTracker(_cfg())
    t.hold("m1")
    assert t.roll("m1") is False
    t.release("m1")
    # Released-but-never-fired: the honest first-fire is still ahead.
    assert t.roll("m1") is True


def test_gate_equals_roll_plus_commit():
    """9. gate() is byte-identical to the pre-split contract: same single random
    draw per re-fire, same mutations — proven by replaying a seeded sequence
    through gate() vs roll()+commit_ship()."""
    random.seed(99)
    t1 = SalienceTracker(_cfg())
    seq1 = []
    for _ in range(20):
        seq1.append(t1.gate("m1"))

    random.seed(99)
    t2 = SalienceTracker(_cfg())
    seq2 = []
    for _ in range(20):
        shipped = t2.roll("m1")
        if shipped:
            t2.commit_ship("m1")
        seq2.append(shipped)

    assert seq1 == seq2, "gate() diverged from roll()+commit_ship()"
    assert abs(t1.current("m1") - t2.current("m1")) < 1e-9
