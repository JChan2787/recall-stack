"""
server.py — standalone FastAPI rerank server for recall-stack.

A DUMB, GENERAL-PURPOSE per-pair scorer. It serves Qwen3-Reranker-0.6B over the
`/v1/rerank` wire format (Cohere/Jina/llama.cpp convention) so it's swap-compatible
— but the scores inside are STEADY ABSOLUTE per-pair P(yes) (transformers path),
not llama.cpp's batch-relative numbers. Same envelope, trustworthy contents.

ARCHITECTURE (locked decision): this is its OWN server, a sibling of the
embedder (5559), NOT in-process inside recall-stack. The HTTP boundary is the crash
firewall — a CUDA OOM / wedged context / hung forward here can NEVER take down the
hub (recall, the HNSW index, the Connection tab). recall-stack is a pure HTTP CLIENT
that degrades to unreranked when this server is down. The operator hand-launches
this and owns the hardware, VRAM, and GPU placement.

THE THREE HEALTH DEPTHS:
  liveness   — the port answers at all (any HTTP response).
  readiness  — GET /health → {model_loaded: bool}. INSTANT, never touches the model
               (a /health that waited on a hung forward would freeze the GUI status
               panel + recall's reachable probe). Cached flag only.
  exercise   — POST /rerank/test → actually runs a forward pass + returns the full
               score board. The only endpoint that exercises the model.

GENERIC GPU PLACEMENT (never hardcoded to any rig):
  - CUDA_VISIBLE_DEVICES env (canonical card-SELECTOR): `=3` picks the 4th card,
    `=0,2` exposes two. Respected even by libs that ignore --device. Masking
    RENUMBERS inside the process (the only visible card becomes cuda:0).
  - --device <any torch device string> (cpu-vs-cuda within what's visible): passed
    straight to model.to(); NOT pre-enumerated. `cuda`, `cuda:N` (any N), `cpu`.
  Convention (avoids the footgun where both fight): use CUDA_VISIBLE_DEVICES to
  PICK the card, and --device only for cpu-vs-cuda. The server is a device-TAKER:
  it exposes the knobs and obeys them, it never enumerates/assumes/caps hardware.

STOP PATH: Ctrl-C / SIGTERM (graceful) — uvicorn drains in-flight requests and the
lifespan teardown frees VRAM. `kill -9` SKIPS the VRAM cleanup (same caveat
llama.cpp carries). Loopback-only bind — never expose beyond localhost. No
lockfile/PID/temp to orphan.
"""

from __future__ import annotations

import argparse
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from reranker import Reranker, RerankError, RerankLoadError, RerankOOM

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("recall-rerank")

# Populated by main() from CLI args before the app starts. The lifespan reads them.
_CONFIG: dict = {
    "model_path": "",
    "device": "cuda",
    "max_length": 8192,
    "dtype": "bfloat16",
}

# The single module-level model handle. None until the lifespan loads it; stays a
# Reranker object (with loaded=False) on a load FAILURE so /health can report why.
reranker: Optional[Reranker] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: load the model + warm it up (so `ready` means HOT). A load
    FAILURE does NOT crash the process — the server stays up with model_loaded=False
    and /health reports the reason (the llama.cpp "stay up, say why" bar).
    Shutdown: release VRAM (del model + empty_cache) on graceful stop.
    """
    global reranker
    reranker = Reranker(
        model_path=_CONFIG["model_path"],
        device=_CONFIG["device"],
        max_length=_CONFIG["max_length"],
        torch_dtype=_CONFIG["dtype"],
    )
    try:
        reranker.load()
        reranker.warmup()
    except RerankLoadError as e:
        # Stay up, not ready. /health carries the reason; /v1/rerank returns a clean
        # error body. The operator queries the running server to learn what's wrong
        # instead of guessing at a vanished process.
        logger.error("MODEL LOAD FAILED — server is UP but NOT READY: %s", e)
    yield
    # ── graceful teardown ──────────────────────────────────────────────────
    if reranker is not None:
        reranker.unload()


app = FastAPI(title="recall-rerank", version="1.0.0", lifespan=lifespan)


# ── Wire-format models (match /v1/rerank: Cohere/Jina/llama.cpp) ───────────


class RerankRequest(BaseModel):
    # `model` accepted for format-compat (ignored — we serve whatever was launched).
    model: str = "default"
    query: str = ""
    documents: list[str] = []
    # top_n accepted for format-compat but NOT used to trim — the server scores +
    # returns EVERYTHING so the Probe can show all scores and recall owns the
    # keep-line. Present so a standard /v1/rerank client doesn't break.
    top_n: Optional[int] = None
    # Superset of the standard format: a caller-specific instruction. recall-stack
    # owns this string (in its config) and passes it per call; the server stays a
    # dumb general scorer with a sane default when it's absent.
    instruct: Optional[str] = None


class RerankResultItem(BaseModel):
    index: int
    relevance_score: float


class RerankResponse(BaseModel):
    results: list[RerankResultItem] = []
    usage: dict = {}
    # Non-standard but honest: when the model is down/erroring, this carries why
    # (recall logs it; a standard client ignores unknown fields).
    error: Optional[str] = None


@app.get("/health")
def health() -> dict:
    """
    READINESS — instant, never touches the model (self-protection). Returns the
    CACHED loaded flag + last-known state so a hung forward pass can NEVER freeze
    this endpoint (which would freeze recall's reachable probe + the GUI panel).
    """
    if reranker is None:
        return {"service": "ok", "model_loaded": False, "detail": "starting up"}
    return {
        "service": "ok",
        "model_loaded": reranker.loaded,
        "detail": reranker.load_error or "ready" if not reranker.loaded else "ready",
        "model_path": reranker.model_path,
        "device": reranker.device,
        "dtype": reranker.torch_dtype,
    }


@app.post("/v1/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest) -> RerankResponse:
    """
    Score every document against the query, return ALL scores unfiltered (recall
    owns the keep-line). NEVER 500s (the llama.cpp bar): a not-ready model or a
    scoring failure rides in `error` with an empty results list, 200.
    """
    if reranker is None or not reranker.loaded:
        detail = (reranker.load_error if reranker else None) or "model not loaded"
        return RerankResponse(results=[], usage={}, error=detail)
    if not req.documents:
        return RerankResponse(results=[], usage={"documents": 0})

    try:
        scores = reranker.score(req.query, req.documents, instruction=req.instruct)
    except RerankOOM as e:
        return RerankResponse(results=[], usage={}, error=str(e))
    except RerankError as e:
        return RerankResponse(results=[], usage={}, error=str(e))

    results = [
        RerankResultItem(index=i, relevance_score=s) for i, s in enumerate(scores)
    ]
    return RerankResponse(
        results=results,
        usage={"documents": len(req.documents), "query_chars": len(req.query)},
    )


class RerankTestRequest(BaseModel):
    query: str = ""
    documents: list[str] = []
    instruct: Optional[str] = None


class RerankTestItem(BaseModel):
    index: int
    score: float
    document: str


class RerankTestResponse(BaseModel):
    ok: bool
    query: str
    sorted_results: list[RerankTestItem] = []
    note: str = ""


@app.post("/rerank/test", response_model=RerankTestResponse)
def rerank_test(req: RerankTestRequest) -> RerankTestResponse:
    """
    EXERCISE depth — the score-board Probe. Actually runs a forward pass and
    returns EVERY document with its score, SORTED high→low, so the operator can SEE
    the separation and pick the keep-line by eye. Also the model's real sanity canary
    (it's the only endpoint that proves the forward path works end-to-end). Always
    200 — a failure rides in ok:false + note.
    """
    if reranker is None or not reranker.loaded:
        detail = (reranker.load_error if reranker else None) or "model not loaded"
        return RerankTestResponse(ok=False, query=req.query, note=detail)
    if not req.documents:
        return RerankTestResponse(ok=False, query=req.query, note="no documents to score")
    try:
        scores = reranker.score(req.query, req.documents, instruction=req.instruct)
    except RerankError as e:
        return RerankTestResponse(ok=False, query=req.query, note=str(e))

    items = [
        RerankTestItem(index=i, score=s, document=d)
        for i, (s, d) in enumerate(zip(scores, req.documents))
    ]
    items.sort(key=lambda x: x.score, reverse=True)
    spread = (
        f"top={items[0].score:.4g} bottom={items[-1].score:.4g}" if items else "—"
    )
    return RerankTestResponse(
        ok=True, query=req.query, sorted_results=items,
        note=f"{len(items)} scored, sorted high→low ({spread})",
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="recall-rerank — standalone Qwen3-Reranker-0.6B server."
    )
    p.add_argument(
        "-m", "--model", required=True,
        help="path to the Qwen3-Reranker-0.6B-hf repo "
             r"(e.g. D:\models\Qwen3-Reranker-0.6B-hf)",
    )
    p.add_argument("--host", default="127.0.0.1", help="bind host (loopback only)")
    p.add_argument("--port", type=int, default=5562, help="bind port (sibling of 5559)")
    p.add_argument(
        "--device", default="cuda",
        help="ANY torch device string, passed straight to model.to(): "
             "'cuda', 'cuda:N' (any N), 'cpu'. NOT enumerated. Use "
             "CUDA_VISIBLE_DEVICES to PICK a card; --device for cpu-vs-cuda.",
    )
    p.add_argument("--max-length", type=int, default=8192, help="token cap per pair")
    p.add_argument(
        "--dtype", default="bfloat16",
        choices=["bfloat16", "float16", "float32"], help="model dtype",
    )
    args = p.parse_args()

    _CONFIG["model_path"] = args.model
    _CONFIG["device"] = args.device
    _CONFIG["max_length"] = args.max_length
    _CONFIG["dtype"] = args.dtype

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    logger.info(
        "recall-rerank starting: %s on %s (CUDA_VISIBLE_DEVICES=%s) → %s:%d",
        args.model, args.device, cvd if cvd is not None else "<unset>",
        args.host, args.port,
    )
    # Single worker by design: the model loads ONCE (~1.2GB). --workers N would
    # reload it N times = N×VRAM — a footgun we refuse by not exposing it here.
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
