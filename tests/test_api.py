"""
test_api.py — HTTP-layer proof of the Phase-4+ endpoints.

EMBED + API tier: FastAPI TestClient over the route layer. Each test gets a FRESH
per-test corpus via the `api_client` fixture (conftest rebinds the module-global
store/codex/embedder to throwaway dirs, restored after) — the answer to a
one-shared-mutable-store cascade. The 28 sequential checks are independent tests,
each seeding only what it needs.
"""

from __future__ import annotations

import time

import pytest

pytestmark = pytest.mark.embed


# ── helpers ─────────────────────────────────────────────────────────────────


def _seed(client, scope, content, occurred=None):
    body = {"scope": scope, "content": content}
    if occurred:
        body["occurred"] = occurred
    return client.post("/seed", json=body).json()["id"]


# 1. /health new fields.
def test_health_new_fields(api_client):
    h = api_client.get("/health").json()
    assert {"lexical_sweep", "salience", "force_pending", "gate"} <= set(h)
    assert {"enabled", "default_window", "turn", "open_holds"} <= set(h["gate"])


# 2. /seed + /memories.
def test_seed_and_browse(api_client):
    _seed(api_client, "alpha", "Memory one about the bridge.", "2026-04-19")
    _seed(api_client, "alpha", "Memory two about the deploy.")
    listed = api_client.get("/memories", params={"scope": "alpha"}).json()["memories"]
    assert len(listed) == 2


# 3. /memory/meta disable → still browsable.
def test_meta_disable_still_browsable(api_client):
    mid = _seed(api_client, "alpha", "togglable memory")
    api_client.post("/memory/meta", json={"scope": "alpha", "id": mid, "enabled": False})
    listed = api_client.get("/memories", params={"scope": "alpha"}).json()["memories"]
    disabled = next((m for m in listed if m["id"] == mid), None)
    assert disabled and disabled["metadata"].get("enabled") is False


# 4. /memory/meta occurred set + clear.
def test_meta_occurred_set_clear(api_client):
    mid = _seed(api_client, "alpha", "dated memory")
    api_client.post("/memory/meta", json={"scope": "alpha", "id": mid, "occurred": "2026-03-03"})
    set_m = next(m for m in api_client.get("/memories", params={"scope": "alpha"}).json()["memories"] if m["id"] == mid)
    api_client.post("/memory/meta", json={"scope": "alpha", "id": mid, "occurred": ""})
    clr_m = next(m for m in api_client.get("/memories", params={"scope": "alpha"}).json()["memories"] if m["id"] == mid)
    assert set_m["metadata"].get("occurred") == "2026-03-03"
    assert "occurred" not in clr_m["metadata"]


# 5. /memory/meta codex_refs set + clear.
def test_meta_codex_refs_set_clear(api_client):
    mid = _seed(api_client, "alpha", "anchorable memory")
    api_client.post("/memory/meta", json={"scope": "alpha", "id": mid, "codex_refs": ["codex_x"]})
    set_l = next(m for m in api_client.get("/memories", params={"scope": "alpha"}).json()["memories"] if m["id"] == mid)
    api_client.post("/memory/meta", json={"scope": "alpha", "id": mid, "codex_refs": []})
    clr_l = next(m for m in api_client.get("/memories", params={"scope": "alpha"}).json()["memories"] if m["id"] == mid)
    assert set_l["metadata"].get("codex_refs") == ["codex_x"]
    assert not clr_l["metadata"].get("codex_refs")


# 6. /memory/edit re-key.
def test_memory_edit_rekeys(api_client):
    mid = _seed(api_client, "alpha", "Memory one.")
    e = api_client.post("/memory/edit", json={"scope": "alpha", "id": mid, "content": "Memory one, edited."}).json()
    ids_now = {m["id"] for m in api_client.get("/memories", params={"scope": "alpha"}).json()["memories"]}
    assert e["ok"] and e["id"] != mid
    assert e["id"] in ids_now and mid not in ids_now


# 7. /memory/move.
def test_memory_move(api_client):
    mid = _seed(api_client, "alpha", "movable memory")
    mv = api_client.post("/memory/move", json={"src_scope": "alpha", "id": mid, "dst_scope": "beta"}).json()
    beta = api_client.get("/memories", params={"scope": "beta"}).json()["memories"]
    assert mv["ok"] and len(beta) == 1 and beta[0]["id"] == mid


# 8. /memory/delete + missing no-op.
def test_memory_delete_and_missing(api_client):
    mid = _seed(api_client, "beta", "deletable memory")
    d_ok = api_client.post("/memory/delete", json={"scope": "beta", "id": mid}).json()
    d_miss = api_client.post("/memory/delete", json={"scope": "beta", "id": "f" * 64}).json()
    assert d_ok["ok"] is True and d_miss["ok"] is False


# 9. /seed-codex + enriched /codex.
def test_seed_codex_enriched(api_client):
    mid = _seed(api_client, "alpha", "anchor for codex_alpha")
    api_client.post("/seed-codex", json={"id": "codex_alpha", "content": "payload A", "index": "g1"})
    api_client.post("/seed-codex", json={"id": "codex_beta", "content": "payload B", "index": "g1", "keywords": ["beta"]})
    api_client.post("/memory/meta", json={"scope": "alpha", "id": mid, "codex_refs": ["codex_alpha"]})
    by_id = {e["id"]: e for e in api_client.get("/codex").json()["entries"]}
    assert by_id["codex_alpha"]["content"] == "payload A"
    assert by_id["codex_alpha"]["inbound_refs"] == 1
    assert by_id["codex_beta"]["inbound_refs"] == 0  # orphan


# 10. /codex/toggle + /codex/index-toggle.
def test_codex_gate_toggles(api_client):
    api_client.post("/seed-codex", json={"id": "codex_alpha", "content": "payload A", "index": "g1"})
    api_client.post("/codex/toggle", json={"id": "codex_alpha", "enabled": False})
    api_client.post("/codex/index-toggle", json={"index": "g1", "enabled": False})
    cx = api_client.get("/codex").json()
    by_id = {e["id"]: e for e in cx["entries"]}
    assert by_id["codex_alpha"]["enabled"] is False
    assert cx["indexes"]["g1"]["enabled"] is False


# 11. /codex/edit.
def test_codex_edit(api_client):
    api_client.post("/seed-codex", json={"id": "codex_beta", "content": "payload B", "index": "g1"})
    api_client.post("/codex/edit", json={"id": "codex_beta", "content": "payload B v2", "keywords": ["b2"], "index": "g2"})
    e = next(x for x in api_client.get("/codex").json()["entries"] if x["id"] == "codex_beta")
    assert e["content"] == "payload B v2" and e["keywords"] == ["b2"] and e["index"] == "g2"


# 12. /codex/delete.
def test_codex_delete(api_client):
    api_client.post("/seed-codex", json={"id": "codex_beta", "content": "payload B", "index": "g1"})
    api_client.post("/codex/delete", json={"id": "codex_beta"})
    ids_now = {x["id"] for x in api_client.get("/codex").json()["entries"]}
    assert "codex_beta" not in ids_now


# 13. /salience inspect + set.
def test_salience_round_trip(api_client):
    api_client.post("/seed-codex", json={"id": "codex_alpha", "content": "payload A", "index": "g1"})
    api_client.post("/salience/set", json={"id": "codex_alpha", "salience": 0.42})
    sal = api_client.get("/salience").json()
    assert sal["enabled"] and abs(sal["tracked"].get("codex_alpha", -1) - 0.42) < 1e-6


# 14. /sweep-toggle reflected in /health.
def test_sweep_toggle(api_client):
    before = api_client.get("/health").json()["lexical_sweep"]
    api_client.post("/sweep-toggle", json={"enabled": not before})
    after = api_client.get("/health").json()["lexical_sweep"]
    assert after == (not before)


# 15. /threshold set + clamp.
def test_threshold_set_and_clamp(api_client):
    t = api_client.post("/threshold", json={"threshold": 0.45}).json()
    h = api_client.get("/health").json()
    clamp = api_client.post("/threshold", json={"threshold": 1.5}).json()
    assert abs(t["threshold"] - 0.45) < 1e-6
    assert abs(t["max_distance"] - 0.55) < 1e-6
    assert abs(h["relevance_threshold"] - 0.45) < 1e-6
    assert abs(clamp["threshold"] - 1.0) < 1e-6  # 1.5 clamped


# 16. /probe raw distances + passes consistency.
def test_probe_shape_and_consistency(api_client):
    _seed(api_client, "alpha", "Memory one about the bridge.")
    _seed(api_client, "alpha", "Memory two about the deploy.")
    pr = api_client.post("/probe", json={"query": "the bridge to the game client"}).json()
    assert {"hits", "max_distance", "threshold"} <= set(pr)
    assert all({"distance", "passes", "scope", "content"} <= set(hit) for hit in pr["hits"])
    assert all(hit["passes"] == (hit["distance"] <= pr["max_distance"]) for hit in pr["hits"])
    assert api_client.post("/probe", json={"query": ""}).json()["hits"] == []


# 17. /scope create + dup + invalid.
def test_scope_create_dup_invalid(api_client):
    cr = api_client.post("/scope", json={"name": "gamma_empty"}).json()
    in_scopes = "gamma_empty" in api_client.get("/scopes").json()["scopes"]
    dup = api_client.post("/scope", json={"name": "gamma_empty"}).json()
    bad = api_client.post("/scope", json={"name": "x"}).json()  # too short
    assert cr["ok"] and cr["note"] == "created" and in_scopes
    assert dup["ok"] and dup["note"] == "already existed"
    assert bad["ok"] is False


# 18. bad scope name degrades cleanly (no 500).
def test_bad_scope_name_no_500(api_client):
    seed_bad = api_client.post("/seed", json={"scope": "spaces are not valid", "content": "x"})
    browse_bad = api_client.get("/memories", params={"scope": "spaces are not valid"})
    assert seed_bad.status_code == 400  # clean rejection, not 500
    assert browse_bad.status_code == 200
    assert browse_bad.json()["memories"] == []


# 19. /codex/index create + dup + invalid.
def test_codex_index_create_dup_invalid(api_client):
    ix = api_client.post("/codex/index", json={"name": "loadouts"}).json()
    listed = "loadouts" in api_client.get("/codex").json()["indexes"]
    dup = api_client.post("/codex/index", json={"name": "loadouts"}).json()
    bad = api_client.post("/codex/index", json={"name": "bad name"}).json()  # space
    assert ix["ok"] and ix["note"] == "created" and listed
    assert dup["ok"] and dup["note"] == "already existed"
    assert bad["ok"] is False


# 20. /codex/selective + seed selective fields.
def test_codex_selective(api_client):
    api_client.post("/seed-codex", json={
        "id": "codex_sel", "content": "sel payload", "index": "g1",
        "keywords": ["mini"], "selective": True,
        "secondary_keys": ["conda"], "selective_logic": "AND_ALL",
    })
    seeded = next(x for x in api_client.get("/codex").json()["entries"] if x["id"] == "codex_sel")
    sel_ok = api_client.post("/codex/selective", json={
        "id": "codex_sel", "selective": True, "secondary_keys": ["env"], "selective_logic": "NOT_ANY",
    }).json()
    flipped = next(x for x in api_client.get("/codex").json()["entries"] if x["id"] == "codex_sel")
    sel_bad = api_client.post("/codex/selective", json={
        "id": "codex_sel", "selective": True, "secondary_keys": ["x"], "selective_logic": "BOGUS",
    }).json()
    sel_miss = api_client.post("/codex/selective", json={
        "id": "nope", "selective": True, "secondary_keys": [], "selective_logic": "AND_ANY",
    }).json()
    assert seeded.get("selective") is True
    assert seeded.get("secondary_keys") == ["conda"] and seeded.get("selective_logic") == "AND_ALL"
    assert sel_ok["ok"]
    assert flipped["selective_logic"] == "NOT_ANY" and flipped["secondary_keys"] == ["env"]
    assert sel_bad["ok"] is False and sel_miss["ok"] is False


# 21. group management over HTTP (scope + index).
def test_group_management_http(api_client):
    # Scope: seed → rename → collision → delete → absent.
    _seed(api_client, "grp_src", "a memory to carry through rename")
    sc_ren = api_client.post("/scope/rename", json={"old": "grp_src", "new": "grp_dst"}).json()
    scopes_ren = api_client.get("/scopes").json()["scopes"]
    # Make a target scope to collide onto, then attempt the rename collision.
    _seed(api_client, "existing_scope", "x")
    sc_collide = api_client.post("/scope/rename", json={"old": "grp_dst", "new": "existing_scope"}).json()
    sc_del = api_client.post("/scope/delete", json={"name": "grp_dst"}).json()
    scopes_del = api_client.get("/scopes").json()["scopes"]
    sc_del_miss = api_client.post("/scope/delete", json={"name": "ghost_scope"}).json()
    assert sc_ren["ok"] and "grp_dst" in scopes_ren and "grp_src" not in scopes_ren
    assert sc_collide["ok"] is False
    assert sc_del["ok"] and "grp_dst" not in scopes_del
    assert sc_del_miss["ok"] is False

    # Index: seed two → rename → refiled → collision → delete-with-children → absent.
    api_client.post("/seed-codex", json={"id": "gi1", "content": "x", "index": "ix_src"})
    api_client.post("/seed-codex", json={"id": "gi2", "content": "y", "index": "ix_src"})
    ix_ren = api_client.post("/codex/index/rename", json={"old": "ix_src", "new": "ix_dst"}).json()
    cx = api_client.get("/codex").json()
    refiled = all(e["index"] == "ix_dst" for e in cx["entries"] if e["id"] in ("gi1", "gi2"))
    api_client.post("/seed-codex", json={"id": "gd1", "content": "z", "index": "ix_collide"})
    ix_collide = api_client.post("/codex/index/rename", json={"old": "ix_dst", "new": "ix_collide"}).json()
    ix_del = api_client.post("/codex/index/delete", json={"name": "ix_dst"}).json()
    cx_del = api_client.get("/codex").json()
    children_gone = not any(e["id"] in ("gi1", "gi2") for e in cx_del["entries"])
    ix_del_miss = api_client.post("/codex/index/delete", json={"name": "ghost_ix"}).json()
    assert ix_ren["ok"] and "ix_dst" in cx["indexes"] and "ix_src" not in cx["indexes"]
    assert refiled
    assert ix_collide["ok"] is False
    assert ix_del["ok"] and "ix_dst" not in cx_del["indexes"] and children_gone
    assert ix_del_miss["ok"] is False


# 22. /embed/test.
def test_embed_test(api_client, live_base, live_model, live_dim, wrong_dim):
    good = api_client.post("/embed/test", json={
        "base_url": live_base, "model": live_model, "expected_dim": live_dim
    }).json()
    bad_url = api_client.post("/embed/test", json={"base_url": "ftp://nope"}).json()
    wd = api_client.post("/embed/test", json={
        "base_url": live_base, "model": live_model, "expected_dim": wrong_dim
    }).json()
    assert good["ok"] and good["dim"] == live_dim
    assert bad_url["ok"] is False and "http" in bad_url["detail"]
    assert wd["ok"] is False and "mismatch" in wd["detail"].lower()


# 23. /embed/config: invalid, model-change gate, same-model persist.
def test_embed_config_gate(api_client, live_base, live_dim):
    import os

    _seed(api_client, "alpha", "a memory so the corpus is populated for the gate")
    cfg_bad = api_client.post("/embed/config", json={
        "base_url": "ftp://x", "model": "m", "embed_dim": live_dim
    }).json()
    h_before = api_client.get("/health").json()
    cfg_gate = api_client.post("/embed/config", json={
        "base_url": live_base, "model": "some-other-model", "embed_dim": live_dim
    }).json()
    h_mid = api_client.get("/health").json()
    cfg_same = api_client.post("/embed/config", json={
        "base_url": live_base, "model": h_before["embed_model"], "embed_dim": live_dim
    }).json()
    cfg_path = os.environ["RECALL_STACK_CONFIG_PATH"]
    from pathlib import Path
    persisted = Path(cfg_path).exists() and h_before["embed_model"] in Path(cfg_path).read_text(encoding="utf-8")
    assert cfg_bad["ok"] is False
    assert cfg_gate["ok"] is False and cfg_gate["requires_confirm"] is True
    assert cfg_gate["memories"] >= 1 and h_mid["embed_model"] == h_before["embed_model"]  # not mutated
    assert cfg_same["ok"] is True and cfg_same["migrated"] is False and persisted


# 24. /embed/models.
def test_embed_models(api_client, live_base, live_dim):
    em_good = api_client.get("/embed/models", params={"base_url": live_base}).json()
    em_bad = api_client.get("/embed/models", params={"base_url": "http://127.0.0.1:9"}).json()
    reported = [m.get("dim") for m in em_good["models"] if m.get("dim") is not None]
    assert em_good["ok"] and len(em_good["models"]) >= 1
    assert all(d == live_dim for d in reported)
    assert em_bad["ok"] is False and em_bad["models"] == []


# 25. /top-k set + clamp.
def test_top_k_set_and_clamp(api_client):
    tk = api_client.post("/top-k", json={"top_k": 8}).json()
    health = api_client.get("/health").json().get("top_k")
    hi = api_client.post("/top-k", json={"top_k": 999}).json()
    lo = api_client.post("/top-k", json={"top_k": 0}).json()
    assert tk["ok"] and tk["top_k"] == 8 and health == 8
    assert hi["top_k"] == 20 and lo["top_k"] == 1


# 26. /embed/config background re-embed.
def test_embed_config_background_reembed(api_client, live_base, live_dim):
    _seed(api_client, "alpha", "a memory to re-embed in the background")
    h_pre = api_client.get("/health").json()
    new_model = "bg-reembed-probe-model"
    start = api_client.post("/embed/config", json={
        "base_url": live_base, "model": new_model, "embed_dim": live_dim, "confirm": True
    }).json()
    assert start["ok"] is True and start["status"] == "running" and start["migrated"] is True

    final = {}
    for _ in range(100):
        p = api_client.get("/embed/config/progress").json()
        if p["status"] in ("done", "error"):
            final = p
            break
        time.sleep(0.1)

    h_post = api_client.get("/health").json()
    assert final.get("status") == "done"
    assert final.get("done") == final.get("total")
    assert h_post["embed_model"] == new_model
    assert h_post["reembed"]["status"] == "done"
    assert h_pre["embed_model"] != new_model


# 27. /chunk-config set + clamp.
def test_chunk_config_set_and_clamp(api_client):
    cc = api_client.post("/chunk-config", json={"max_tokens": 300, "overlap": 30}).json()
    health = api_client.get("/health").json().get("chunking", {})
    hi = api_client.post("/chunk-config", json={"max_tokens": 99999, "overlap": 10}).json()
    lo = api_client.post("/chunk-config", json={"max_tokens": 2, "overlap": 0}).json()
    ov = api_client.post("/chunk-config", json={"max_tokens": 100, "overlap": 500}).json()
    assert cc["ok"] and cc["max_tokens"] == 300 and cc["overlap"] == 30
    assert health.get("max_tokens") == 300 and health.get("overlap") == 30
    assert hi["max_tokens"] == 2000 and lo["max_tokens"] == 8
    assert ov["max_tokens"] == 100 and ov["overlap"] == 99


# 28. /chunk/preview.
def test_chunk_preview(api_client):
    atomic = api_client.post("/chunk/preview", json={"text": "one short atomic memory"}).json()
    big = api_client.post("/chunk/preview", json={"text": "token " * 400, "max_tokens": 50, "overlap": 5}).json()
    assert atomic["ok"] and atomic["count"] == 1
    assert big["count"] >= 2
    assert all(c["tokens"] <= 50 for c in big["chunks"])
    assert all("tokens" in c and "index" in c for c in big["chunks"])
    assert big["max_tokens"] == 50 and big["overlap"] == 5


# ── gate endpoints ───────────────────────────────────────────────────────────


@pytest.fixture
def gate_state_restore():
    """Save/restore the module-global gate state the api_client fixture doesn't
    touch (service_state.gate_* + the tracker), so a gate API test can flip the
    switch without leaking into other tests."""
    import src.api as api
    saved = (api.service_state.gate_enabled, api.service_state.gate_window, api.gate_tracker)
    yield
    api.service_state.gate_enabled, api.service_state.gate_window, api.gate_tracker = saved


# 29. /gate-toggle flips the switch + builds a tracker; /health reflects it.
def test_gate_toggle_and_health(api_client, gate_state_restore):
    t = api_client.post("/gate-toggle", json={"enabled": True}).json()
    assert t["ok"]
    h = api_client.get("/health").json()
    assert h["gate"]["enabled"] is True
    off = api_client.post("/gate-toggle", json={"enabled": False}).json()
    assert off["ok"]
    assert api_client.get("/health").json()["gate"]["enabled"] is False


# 30. /gate-window sets the global default + clamps to [1, 50].
def test_gate_window_set_and_clamp(api_client, gate_state_restore):
    ok = api_client.post("/gate-window", json={"gate_window": 7}).json()
    assert ok["ok"] and api_client.get("/health").json()["gate"]["default_window"] == 7
    lo = api_client.post("/gate-window", json={"gate_window": 0}).json()
    hi = api_client.post("/gate-window", json={"gate_window": 9999}).json()
    assert api_client.get("/health").json()["gate"]["default_window"] == 50  # hi clamp held last
    assert lo["note"] and hi["note"]


# 31. /memory/meta with a dangling gate_on → HTTP 400 (referential integrity).
def test_meta_bad_gate_on_is_400(api_client, gate_state_restore):
    mid = _seed(api_client, "alpha", "a gatable memory")
    r = api_client.post("/memory/meta", json={"scope": "alpha", "id": mid, "gate_on": "ghost-uid"})
    assert r.status_code == 400
    assert "unknown mem_uid" in r.json()["detail"]


# 31b. /memory/meta gate_window over the wire: 0 CLEARS the per-memory
# override (the drawer's blank-box save), negative → 400. The gate edge survives
# the window clear untouched.
def test_meta_gate_window_zero_clears_over_wire(api_client, gate_state_restore):
    import src.api as api  # the fixture rebound api.store to this test's fresh store
    a_id = _seed(api_client, "alpha", "gate target memory about coffee")
    a_uid = api.store.uid_for("alpha", a_id)
    b_id = _seed(api_client, "alpha", "gated dependent memory about deploys")
    ok = api_client.post("/memory/meta", json={"scope": "alpha", "id": b_id, "gate_on": a_uid, "gate_window": 9})
    assert ok.json()["ok"]
    listed = {m["id"]: m for m in api_client.get("/memories", params={"scope": "alpha"}).json()["memories"]}
    assert listed[b_id]["metadata"].get("gate_window") == 9
    # 0 clears the override; gate_on survives.
    clr = api_client.post("/memory/meta", json={"scope": "alpha", "id": b_id, "gate_window": 0})
    assert clr.json()["ok"]
    listed = {m["id"]: m for m in api_client.get("/memories", params={"scope": "alpha"}).json()["memories"]}
    assert listed[b_id]["metadata"].get("gate_window") is None
    assert listed[b_id]["metadata"].get("gate_on") == a_uid
    # Negative is still a loud curation reject.
    bad = api_client.post("/memory/meta", json={"scope": "alpha", "id": b_id, "gate_window": -2})
    assert bad.status_code == 400 and "gate_window" in bad.json()["detail"]


# 32. /memory/meta self-gate → HTTP 400.
def test_meta_self_gate_is_400(api_client, gate_state_restore):
    mid = _seed(api_client, "alpha", "self-gating memory")
    import src.api as api  # the fixture rebound api.store to this test's fresh store
    uid = api.store.uid_for("alpha", mid)
    r = api_client.post("/memory/meta", json={"scope": "alpha", "id": mid, "gate_on": uid})
    assert r.status_code == 400 and "self-gate" in r.json()["detail"]


# 33. /gates inspect endpoint surfaces gated memories + their window status.
def test_gates_inspect(api_client, gate_state_restore):
    api_client.post("/gate-toggle", json={"enabled": True})
    import src.api as api
    a_id = _seed(api_client, "alpha", "gate-memory A about coffee")
    a_uid = api.store.uid_for("alpha", a_id)
    b_id = _seed(api_client, "alpha", "gated memory B about deploys")
    api_client.post("/memory/meta", json={"scope": "alpha", "id": b_id, "gate_on": a_uid})
    g = api_client.get("/gates").json()
    assert g["enabled"] is True
    gm = g["gated_memories"]
    assert any(m["gate_on"] == a_uid and m["dangling"] is False for m in gm)


# 34. /probe carries the gate layer's per-hit verdict, so a
# vector PASS behind a closed window is never read as "would inject" (a real
# confusion once observed live: 2/2 PASS while production correctly shipped zero).
# `passes` itself stays pure vector+floor truth — the rerank score-board feeds on it.
def test_probe_gate_state(api_client, gate_state_restore):
    import src.api as api
    from src.gate import GateTracker

    orig_thr = api.service_state.relevance_threshold
    try:
        api_client.post("/gate-toggle", json={"enabled": True})
        api.gate_tracker = GateTracker()  # deterministic clock (turn 0, no history)
        api_client.post("/threshold", json={"threshold": 0.0})  # accept-all: isolate the gate

        a_id = _seed(api_client, "alpha", "gate-memory A about coffee roasts")
        a_uid = api.store.uid_for("alpha", a_id)
        b_id = _seed(api_client, "alpha", "gated memory B about blue-green deploys")
        api_client.post("/memory/meta", json={"scope": "alpha", "id": b_id, "gate_on": a_uid})

        probe = api_client.post("/probe", json={"query": "how do the deploys work"}).json()
        by_id = {h["content"]: h for h in probe["hits"]}
        a_hit = by_id["gate-memory A about coffee roasts"]
        b_hit = by_id["gated memory B about blue-green deploys"]
        assert a_hit["gate_state"] is None, "ungated memory must carry no gate verdict"
        assert b_hit["gate_state"] == "closed", "A never fired — B's window never opened"
        assert b_hit["passes"] is True, "the badge must not corrupt the vector verdict"
        assert "gate-closed" in probe["note"]

        # A fires (turn 0) and the clock advances into B's window [1, window] —
        # the same end-of-recall tick phase production runs, so the probe's
        # verdict IS the next in-flight turn's.
        api.gate_tracker.record_ship(a_uid)
        api.gate_tracker.tick()
        probe = api_client.post("/probe", json={"query": "how do the deploys work"}).json()
        b_hit = next(h for h in probe["hits"] if h["content"].startswith("gated memory B"))
        assert b_hit["gate_state"] == "open"
        assert "gate-closed" not in probe["note"]

        # Master off → the verdict disappears entirely (None, like production's
        # gate=None wiring), not a stale "closed".
        api_client.post("/gate-toggle", json={"enabled": False})
        probe = api_client.post("/probe", json={"query": "how do the deploys work"}).json()
        b_hit = next(h for h in probe["hits"] if h["content"].startswith("gated memory B"))
        assert b_hit["gate_state"] is None
    finally:
        api.service_state.relevance_threshold = orig_thr
