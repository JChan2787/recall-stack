# rerank-service — recall-stack's private reranker

> ⚠️ **SEPARATE PROCESS, same repo.** This ships *inside* `recall-stack/` because it
> is recall's PRIVATE subcomponent — recall is its only consumer, and it faces
> inward (the Go `internal/` instinct: a private organ lives in the tree of the
> thing it serves). But it is **NOT in-process**: you launch it separately, on its
> own port, and recall-stack talks to it over **HTTP**. The location documents
> *ownership*; this README documents *the boundary*. Do NOT `import` it into recall
> — the HTTP boundary is the crash firewall. If a second consumer ever appears,
> extract it back to its own repo then — not before (YAGNI).

Serves `Qwen3-Reranker-0.6B` over the `/v1/rerank` wire format, returning **steady
absolute per-pair P(yes) scores** (0–1) — the keep-or-drop signal recall-stack uses
to drop false-neighbor memories.

It runs as its **own process**, a sibling of the embedder (5559). The HTTP boundary
is the crash firewall: a CUDA OOM / hung forward here can never take down the recall
hub. recall-stack is a pure HTTP client that degrades to *unreranked* when this server
is down. (This is a deliberate, settled design decision.)

## Why transformers, not llama.cpp

The same model on llama.cpp's `--pooling rank` returns **batch-relative** scores
(the same pair reads 2e-10 alone vs 0.99 batched) — unusable for keep-or-drop. This
server runs the model card's per-pair `LogitScore` path via `transformers`, which is
**batch-independent**: the Paris test pair scores `0.9960938` identically whether
scored alone, with 1 junk doc, with 3, or listed last (verified empirically). That
steadiness is the whole point.

## Requirements

Shares recall-stack's **`recall-stack` conda env** — no separate requirements file, no extra
install. This is deliberate: a private subcomponent of recall rides recall's env.
The deps it needs (`torch 2.5.1+cu121`, `transformers 4.57.6`, `fastapi`, `uvicorn`,
`pydantic`) are pinned in the root [requirements.txt](../requirements.txt) (its
"rerank-service" section) — that file is the one source of truth for versions;
note torch's `+cu121` wheel installs from the PyTorch index URL, not bare PyPI.

Model: `Qwen3-Reranker-0.6B-hf` (full HF repo, ~1.2GB), stored anywhere locally —
pass its path with `-m`.

## Launch

> ⚠️ **Launch python DIRECTLY in the activated env — NOT via `conda run`.**
> `conda run -n recall-stack python server.py` spawns uvicorn as a *grandchild*; Ctrl-C
> then hits the `conda run` wrapper, orphaning the real server (verified — an
> orphaned listener was left on 5562). Activate the env first so Ctrl-C reaches the
> server process and the graceful VRAM teardown fires.

```powershell
conda activate recall-stack
cd "<repo>\rerank-service"
python server.py -m "D:\models\Qwen3-Reranker-0.6B-hf" --port 5562
```

Boot loads the model + runs a warmup forward pass; it reports `ready` only when
genuinely hot (~2s). Until then `/health` says `model_loaded: false`.

## GPU placement (generic — works on 1 card or 12)

The server is a **dumb device-taker**: it never enumerates or caps hardware, it
takes the knobs you give it. Two ways to place it, by convention:

- **`CUDA_VISIBLE_DEVICES`** — the canonical *card selector*. Masks which physical
  GPUs the process sees. **Masking renumbers inside the process** (the only visible
  card becomes `cuda:0`).
  ```powershell
  $env:CUDA_VISIBLE_DEVICES = "1"   # pin to the 2nd physical card
  python server.py -m "...\Qwen3-Reranker-0.6B-hf" --port 5562
  ```
- **`--device`** — any torch device string, for *cpu-vs-cuda* within what's visible.
  `cuda` (torch picks), `cuda:N` (any N — passed straight to `model.to()`, so
  `cuda:11` just works on a 12-GPU box), or `cpu`.

Pick **one** convention to avoid the two-fighting footgun: lean `CUDA_VISIBLE_DEVICES`
to choose the card, `--device` only for cpu/cuda. The 0.6B is ~1.2GB fp16 — fits
essentially anything; the point is letting *you* choose placement.

## Stop (graceful — frees VRAM)

**Ctrl-C in the server's console.** uvicorn catches it → the lifespan teardown runs
→ `del model; gc.collect(); torch.cuda.empty_cache()` releases the ~1.2GB promptly
(measured: 1200MB → 8.5MB). On Windows, `taskkill /F` (= SIGKILL) **skips** the
teardown — same caveat llama.cpp carries. Use Ctrl-C. There is no lockfile, PID file,
or temp dir to orphan; the port releases on exit.

## Endpoints (three health depths)

| Endpoint | Depth | Touches the model? |
|---|---|---|
| `GET /health` | **readiness** | NO — cached `model_loaded` flag, instant (a `/health` that waited on a hung forward would freeze recall's reachable probe + the GUI). |
| `POST /v1/rerank` | the contract | yes — scores all docs, returns ALL unfiltered (recall owns the keep-line). Never 500s. |
| `POST /rerank/test` | **exercise** | yes — the score board: every doc + score, sorted high→low. The threshold-tuning Probe + the real sanity canary. |

### `POST /v1/rerank`
```json
{ "model": "default", "query": "…", "documents": ["…", "…"],
  "top_n": null, "instruct": "optional task instruction (recall passes this)" }
```
→ `{ "results": [{"index": 0, "relevance_score": 0.78}, …], "usage": {…}, "error": null }`

`top_n` is accepted for format-compat but **not** used to trim — the server scores
and returns everything so the Probe can show all scores. recall-stack's own
`instruct` string lives in **recall-stack's config**, not here — this server stays a
dumb general scorer with a sane default when `instruct` is absent.

## Failure posture (verified — never 500s on bad input)

- model load fails → server stays UP, `/health` reports `model_loaded:false` + why; `/v1/rerank` returns `error` in the body.
- bad device string / OOM-at-load → fails at boot with a clear `/health` reason.
- CUDA OOM mid-score → caught, `empty_cache()`, clean error body; recall degrades to unreranked (OOM policy: clean-fail, no retry).
- NaN/inf score → sanitized to 0.0 + logged (the silent-poison guard).
- empty docs / missing query → valid empty result, 200. Garbage body → 422 (not 500).
- wrong endpoint (`/v1/embeddings`) → 404 (recall's `RerankClient` detects + degrades).

## Security

Binds **loopback only** (`127.0.0.1:5562`) — never expose beyond localhost.
Single-user tool, not internet-exposed. The GPU flags open no remote surface.
