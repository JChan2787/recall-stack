"""
test_recall_quality.py — recall-quality probe.

EMBED tier, and a SPECIAL one — read this:

    Unlike every other test here, this does NOT use an isolated corpus. It probes the
    LIVE running service (5560) against the deployed corpus — it asserts that a set of
    known milestone memories actually surface for fuzzy queries phrased AROUND the
    concept. It is a recall-QUALITY regression guard, not a logic test, so an isolated
    fixture would defeat its purpose (there'd be nothing real to find). The CASES table
    below must be edited to match memories that actually exist in YOUR corpus.

    Consequences:
      - Needs BOTH 5559 (embed) AND the 5560 service running with a populated corpus.
        Skips cleanly if 5560 is unreachable.
      - Uses /probe (which skips the salience layer), so the salience-decay
        confound does NOT apply here — re-querying can't suppress a probe hit.
      - It reads real data read-only (POST /probe is non-mutating). Safe to run.

    THE BAR (deliberately NOT rank-#1):
        The assertion is "the target memory appears in the top hits AT ALL" (pass) vs.
        "it's absent entirely" (fail). This guards the real, NON-fuzzy danger — the
        landmine where a re-embed leaves recall silently EMPTY (binary: found vs. nothing)
        — without ever failing on harmless semantic rank-shuffle (whether a memory lands
        at #1 vs #2 drifts with the model/corpus and is NOT a regression). The exact rank
        is captured as a non-failing informational note (printed), so recall-quality drift
        is still VISIBLE without making the test flaky. (Loosened from an original
        rank-#1 bar, which cried wolf on noise.)
"""

from __future__ import annotations

import os

import pytest
import requests

pytestmark = pytest.mark.embed

# Override to probe a non-default instance (e.g. a scratch hub seeded with the
# demo corpus): RECALL_STACK_QUALITY_URL=http://127.0.0.1:5570
SERVICE = os.environ.get("RECALL_STACK_QUALITY_URL", "http://127.0.0.1:5560")

# (label, fuzzy query phrased AROUND the concept, substring that MUST appear in a hit)
# These cases target the demo corpus in corpus/seeds/ — ingest it first
# (scripts/ingest_corpus.py --folder corpus/seeds). If you run this against your
# own corpus instead, edit the CASES to match memories that actually exist there.
CASES = [
    ("service-overview",
     "which service owns the company's short links and redirects",
     "shortlink"),
    ("deploy-policy",
     "why do small changes still need to bake in staging before going to production",
     "soak"),
    ("pagination-incident",
     "the incident where deep pages of results went missing after a cursor change",
     "pagination"),
    ("review-convention",
     "the team rule about keeping pull requests small and reviewed quickly",
     "four hundred lines"),
    ("oncall-shape",
     "how does the on-call rotation and shadow drill work",
     "shadow"),
    ("rate-limit-tiers",
     "what happens when an api key gets throttled with a 429 response",
     "retry-after"),
]


@pytest.fixture(scope="module")
def live_service():
    """Skip the whole module if the 5560 service isn't reachable (it's a separate
    process from the embed server, not started by the test harness)."""
    try:
        r = requests.get(f"{SERVICE}/health", timeout=5)
        r.raise_for_status()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"recall service (5560) not reachable: {e}")
    return SERVICE


@pytest.mark.parametrize("label,query,must_contain", CASES, ids=[c[0] for c in CASES])
def test_milestone_memory_surfaces(live_service, label, query, must_contain, capsys):
    """Each milestone memory must SURFACE in the top hits for its fuzzy query.

    PASS = the target appears among the top hits (recall works).
    FAIL = the target is absent entirely (the silent-empty landmine — a real break).

    The target's exact RANK is printed as a non-failing note (so recall-quality drift like
    'ranks #2 not #1' stays visible) but does NOT affect pass/fail — ranking is fuzzy and
    a rank-shuffle is not a regression."""
    r = requests.post(f"{live_service}/probe", json={"query": query, "top_k": 5}, timeout=30)
    assert r.status_code == 200, f"/probe HTTP {r.status_code}: {r.text[:120]}"
    hits = r.json().get("hits", [])
    assert hits, f"{label}: no hits returned at all"

    needle = must_contain.lower()
    rank = next((i for i, h in enumerate(hits) if needle in h["content"].lower()), None)

    # The contract: the target must be present in the top hits. Rank is informational.
    assert rank is not None, (
        f"{label}: target ABSENT from top {len(hits)} hits "
        f"(recall failure — the silent-empty landmine)"
    )
    rank_note = "#1 (nearest)" if rank == 0 else f"#{rank + 1} (present, not nearest - recall drift)"
    with capsys.disabled():
        print(f"\n  [recall] {label:24s} target at {rank_note}, top_dist={hits[0]['distance']:.4f}")
