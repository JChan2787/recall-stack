"""
test_rerank_client.py — RerankClient parsing + the B1–B5 degrade guards.

COLD tier: no live rerank server. We mock requests.post / requests.get so the REAL
RerankClient code (the response parsing, the index re-alignment, the shape/misalign
guards, the never-500 error-field contract) runs against responses WE control. This
is the load-bearing safety net: every one of these failures must raise RerankError,
which recall catches to ship survivors UNRERANKED (the turn always survives).

The server (rerank-service/) always returns HTTP 200 and rides failures in an `error`
field — so HTTP status is NOT the only signal; the client must inspect `error` AND
validate the result set. These tests pin that contract.
"""

from __future__ import annotations

import pytest
import requests

from src.rerank_client import RerankClient, RerankError

URL = "http://127.0.0.1:5562"


# ── Fakes for requests ─────────────────────────────────────────────────────────


class _FakeResp:
    def __init__(self, json_data=None, status=200, raise_for_status=None, text=""):
        self._json = json_data
        self.status_code = status
        self.text = text
        self._raise = raise_for_status

    def raise_for_status(self):
        if self._raise is not None:
            raise self._raise

    def json(self):
        if isinstance(self._json, Exception):
            raise self._json
        return self._json


@pytest.fixture
def client() -> RerankClient:
    return RerankClient(base_url=URL, timeout=2.0, model="default", instruct="")


def _patch_post(monkeypatch, resp_or_exc):
    """Make requests.post return a _FakeResp, or raise an exception."""
    def fake_post(*args, **kwargs):
        if isinstance(resp_or_exc, Exception):
            raise resp_or_exc
        return resp_or_exc
    monkeypatch.setattr(requests, "post", fake_post)


def _patch_get(monkeypatch, resp_or_exc):
    def fake_get(*args, **kwargs):
        if isinstance(resp_or_exc, Exception):
            raise resp_or_exc
        return resp_or_exc
    monkeypatch.setattr(requests, "get", fake_get)


# ── Happy path + index re-alignment ─────────────────────────────────────────────


def test_happy_path_scores_in_input_order(monkeypatch, client):
    """1. Well-formed response → scores returned in INPUT order."""
    _patch_post(monkeypatch, _FakeResp({
        "results": [
            {"index": 0, "relevance_score": 0.9},
            {"index": 1, "relevance_score": 0.1},
        ],
        "usage": {},
    }))
    scores = client.rerank("q", ["doc0", "doc1"])
    assert scores == [0.9, 0.1]


def test_results_out_of_index_order_are_realigned(monkeypatch, client):
    """2. Server returns results in a DIFFERENT order (2,0,1) → client re-aligns by
    `index`, so each doc gets ITS score (never positional trust — the B4 trap)."""
    _patch_post(monkeypatch, _FakeResp({
        "results": [
            {"index": 2, "relevance_score": 0.3},
            {"index": 0, "relevance_score": 0.7},
            {"index": 1, "relevance_score": 0.5},
        ],
    }))
    scores = client.rerank("q", ["d0", "d1", "d2"])
    assert scores == [0.7, 0.5, 0.3]  # by index, not by arrival order


# ── B1 / B2 — connection + timeout ──────────────────────────────────────────────


def test_b1_connection_refused_raises(monkeypatch, client):
    """B1 — server not launched → RerankError."""
    _patch_post(monkeypatch, requests.ConnectionError("refused"))
    with pytest.raises(RerankError, match="[Cc]onnect"):
        client.rerank("q", ["d0"])


def test_b2_timeout_raises(monkeypatch, client):
    """B2 — model hung/cold → RerankError."""
    _patch_post(monkeypatch, requests.Timeout("timed out"))
    with pytest.raises(RerankError, match="timed out"):
        client.rerank("q", ["d0"])


# ── B3 — wrong server ────────────────────────────────────────────────────────────


def test_b3a_http_404_raises(monkeypatch, client):
    """B3a — wrong server (an /v1/embeddings server has no /v1/rerank) → 404 → RerankError."""
    err = requests.HTTPError("404")
    _patch_post(monkeypatch, _FakeResp(status=404, raise_for_status=err, text="Not Found"))
    with pytest.raises(RerankError, match="404"):
        client.rerank("q", ["d0"])


def test_b3b_missing_results_list_raises(monkeypatch, client):
    """B3b — 200 but the body has no `results` list (the embedder's shape) → RerankError."""
    _patch_post(monkeypatch, _FakeResp({"data": [{"embedding": [0.1, 0.2]}]}))
    with pytest.raises(RerankError, match="results"):
        client.rerank("q", ["d0"])


def test_non_json_body_raises(monkeypatch, client):
    """A 200 whose body isn't JSON → RerankError (not an unhandled crash)."""
    _patch_post(monkeypatch, _FakeResp(json_data=ValueError("not json")))
    with pytest.raises(RerankError, match="JSON"):
        client.rerank("q", ["d0"])


# ── B4 — misaligned results ──────────────────────────────────────────────────────


def test_b4a_fewer_scores_than_docs_raises(monkeypatch, client):
    """B4a — 2 scores for 3 docs → RerankError (never silently drop the unscored doc)."""
    _patch_post(monkeypatch, _FakeResp({
        "results": [{"index": 0, "relevance_score": 0.5}, {"index": 1, "relevance_score": 0.5}],
    }))
    with pytest.raises(RerankError, match="misaligned|scores"):
        client.rerank("q", ["d0", "d1", "d2"])


def test_b4b_index_gap_raises(monkeypatch, client):
    """B4b — indices 0,1,3 for 3 docs (count matches but index 2 missing, 3 out of
    range) → RerankError. (count == len but coverage is wrong.)"""
    _patch_post(monkeypatch, _FakeResp({
        "results": [
            {"index": 0, "relevance_score": 0.5},
            {"index": 1, "relevance_score": 0.5},
            {"index": 3, "relevance_score": 0.5},
        ],
    }))
    with pytest.raises(RerankError):
        client.rerank("q", ["d0", "d1", "d2"])


def test_malformed_item_non_numeric_score_raises(monkeypatch, client):
    """A result item with a non-numeric relevance_score → RerankError."""
    _patch_post(monkeypatch, _FakeResp({
        "results": [{"index": 0, "relevance_score": "high"}],
    }))
    with pytest.raises(RerankError, match="malformed"):
        client.rerank("q", ["d0"])


# ── The never-500 error-field contract ───────────────────────────────────────────


def test_server_error_field_raises(monkeypatch, client):
    """The server rides failures (model-not-loaded / OOM) in `error` with results=[]
    at HTTP 200. The client must treat that as a failure → RerankError (degrade)."""
    _patch_post(monkeypatch, _FakeResp({"results": [], "usage": {}, "error": "model not loaded"}))
    with pytest.raises(RerankError, match="model not loaded"):
        client.rerank("q", ["d0"])


# ── Cost guard ───────────────────────────────────────────────────────────────────


def test_empty_documents_no_http_call(monkeypatch, client):
    """Empty documents → [] WITHOUT an HTTP call (client-level cost guard)."""
    called = {"n": 0}
    def fake_post(*a, **k):
        called["n"] += 1
        return _FakeResp({"results": []})
    monkeypatch.setattr(requests, "post", fake_post)
    assert client.rerank("q", []) == []
    assert called["n"] == 0, "rerank() hit the network on an empty document list"


# ── reachable() — readiness, never raises ────────────────────────────────────────


def test_reachable_model_loaded_true(monkeypatch, client):
    _patch_get(monkeypatch, _FakeResp({"service": "ok", "model_loaded": True, "detail": "ready"}))
    ok, detail = client.reachable()
    assert ok is True


def test_reachable_model_not_loaded_false(monkeypatch, client):
    """model_loaded:false → reachable False (readiness, not mere liveness — the port
    answered but the model isn't ready)."""
    _patch_get(monkeypatch, _FakeResp({"service": "ok", "model_loaded": False, "detail": "load failed: bad path"}))
    ok, detail = client.reachable()
    assert ok is False
    assert "bad path" in detail


def test_reachable_unreachable_never_raises(monkeypatch, client):
    """Server down → (False, reason), NEVER an exception (a probe must be safe to call)."""
    _patch_get(monkeypatch, requests.ConnectionError("refused"))
    ok, detail = client.reachable()
    assert ok is False
    assert "unreachable" in detail


# ── /rerank/test-connection endpoint — test-before-apply readiness ping ──────────
# COLD: a bare TestClient over the app (no corpus needed — the endpoint pings only,
# never touches the store/embedder), with requests.get mocked. Pins the endpoint
# contract: always 200 (a down/bad endpoint is a normal result), the bad-URL guard,
# the readiness pass-through, and — the load-bearing invariant — that probing a
# CANDIDATE url NEVER mutates the live global rerank_client (test-before-apply).


@pytest.fixture
def app_client():
    from fastapi.testclient import TestClient
    import src.api as api
    return TestClient(api.app), api


def test_test_connection_bad_url_is_200_not_500(app_client):
    """A non-http URL is a NORMAL result (ok:false), never a 500 — the /embed/test bar."""
    tc, _ = app_client
    r = tc.post("/rerank/test-connection", json={"base_url": "5562"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert "http" in body["detail"].lower()


def test_test_connection_ready_passthrough(monkeypatch, app_client):
    """A reachable, model-loaded candidate → ok:true with the server's detail."""
    tc, _ = app_client
    _patch_get(monkeypatch, _FakeResp({"service": "ok", "model_loaded": True, "detail": "ready"}))
    r = tc.post("/rerank/test-connection", json={"base_url": "http://127.0.0.1:9999"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["base_url"] == "http://127.0.0.1:9999"


def test_test_connection_down_is_200_ok_false(monkeypatch, app_client):
    """Candidate server down → ok:false + reason, NOT a 500 (degrade is a normal result)."""
    tc, _ = app_client
    _patch_get(monkeypatch, requests.ConnectionError("refused"))
    r = tc.post("/rerank/test-connection", json={"base_url": "http://127.0.0.1:9999"})
    assert r.status_code == 200
    assert r.json()["ok"] is False


def test_test_connection_does_not_mutate_live_client(monkeypatch, app_client):
    """test-before-apply MUST be pure: probing a candidate url leaves the live global
    rerank_client (its base_url) untouched. The whole point of test-vs-apply."""
    tc, api = app_client
    before = api.rerank_client.base_url
    _patch_get(monkeypatch, _FakeResp({"service": "ok", "model_loaded": True, "detail": "ready"}))
    tc.post("/rerank/test-connection", json={"base_url": "http://10.0.0.1:7777"})
    assert api.rerank_client.base_url == before
