# recall-stack

A self-hosted, local-first semantic memory service for LLM coding assistants.
It gives Claude Code persistent, cross-session memory: on every message you
type, a `UserPromptSubmit` hook sends the message to a long-running local
service, which embeds it, runs semantic recall over a curated knowledge corpus,
filters the candidates through a five-layer ship pipeline, and returns the
survivors as `additionalContext` — injected into the assistant's context before
your message reaches it.

The retrieval method looks vibes-based on the surface — memories roll
"salience dice" and habituate like an attention span — but every layer is a
deterministic, individually-tested filter: vector threshold → conditional gate
→ salience decay → cross-encoder rerank → ship. The point of the design is
that recalled context should behave like memory (relevant things surface,
recently-repeated things rest) without ever being magic: every decision is
observable in the dashboard, and the pipeline is pinned by ~300 tests.

Everything runs on your own hardware. No cloud APIs, no telemetry; the
embedder and reranker are local model servers, and the corpus is a Chroma
store on disk.

---

## The stack

| Port | Service | Process | Bind |
|------|---------|---------|------|
| 5559 | Embedding server (llama.cpp, e.g. Qwen3-Embedding-4B) | `llama-server` | `127.0.0.1` |
| 5560 | **recall-stack hub** (this repo, FastAPI) | `uvicorn src.api:app` | `127.0.0.1` |
| 5561 | Curation web UI (Next.js, [web/](web/)) | `npm run start` | configurable |
| 5562 | Reranker (e.g. Qwen3-Reranker-0.6B, transformers) | [rerank-service/](rerank-service/README.md) | `127.0.0.1` |

The hub is a pure HTTP client of 5559 and 5562 — if either is down, recall
degrades (empty / unreranked) instead of stalling the turn. The reranker is a
separate process **by design** (a crash firewall: a CUDA fault in the
cross-encoder must not take down the memory service); see
[rerank-service/README.md](rerank-service/README.md).

**GPU placement:** on multi-GPU machines, pin the embedder and reranker to a
card that is *not* driving your display (`CUDA_VISIBLE_DEVICES=...`). A large
activation spike on the display GPU can freeze the desktop on Windows (WDDM).

---

## Architecture

```
Claude Code (UserPromptSubmit hook)
        │  user message (JSON, stdin)
        ▼
hook/user_prompt_submit.py ── any /command → skip (no recall)
        │                  ── /force-activate-mem|codex → arm forced recall
        │  POST /recall
        ▼
src/api.py (FastAPI hub, lifespan-managed)
        ├─ src/recall.py        the ship pipeline (below)
        ├─ src/memory_store.py  Chroma persistent store, scopes, sidecars, migration
        ├─ src/codex_store.py / codex_engine.py   memory-anchored Codex entries
        ├─ src/embedding_client.py → 5559         (OpenAI /v1/embeddings-compatible)
        ├─ src/rerank_client.py    → 5562         (/v1/rerank, degrade-on-failure)
        ├─ src/gate.py / salience.py / chunker.py / force_state.py
        └─ src/config.py / config_writer.py       TOML contract + write-through
```

Corpus on disk (gitignored): `memories/` — the Chroma persistent store plus two
JSON sidecars — and `codex/`. A small fictional demo corpus ships in
[corpus/seeds/](corpus/seeds/) so you can try the system end-to-end.

- **`memories/scope_state.json`** — per-scope enable/disable, hot-reloaded on
  every read: toggling a scope in the GUI takes effect on the next message,
  **no restart**. A scope absent from the sidecar defaults to enabled.
- **`memories/migration_state.json`** — the re-embed migration manifest,
  written *before* any temp collection exists; consumed by the crash-recovery
  janitor. See [Lifecycle](#lifecycle-boot--shutdown--crash-recovery).

## The recall pipeline (order is load-bearing)

`recall()` runs five layers in this order — reordering was evaluated and
rejected; the suite pins the order:

1. **Vector threshold.** Embed the message, search every *enabled* scope,
   keep hits under `relevance_threshold` (cosine distance; 0 = exact).
   With `relevance_floor_enabled`, a memory carrying a per-memory
   `relevance_floor` is judged against `max(global, floor)` — a floor can only
   *tighten* that memory's bar, never loosen it. Floor physics: a verbatim
   query embeds at distance ≈ 0 and legitimately clears ANY floor; floors
   guard against paraphrase/generic drift, not exact asks.
2. **Gate veto.** A memory B with `gate_on = <mem_uid of A>` ships only inside
   the turn-window opened by A itself shipping (`[X+gap, X+window]`). A pure
   FILTER — it never summons B. While B's window is open, A is held at
   salience 0 (flatten-hold, no recovery) so it can't re-open the window every
   turn. The veto runs BEFORE salience so a vetoed B doesn't habituate.
3. **Salience dice (anti-clutter).** First fire is deterministic; after that
   `rand < s` with `s` decaying ×`salience_decay` per ship, recovering
   +`salience_recovery` per user message, floored at `salience_floor`. The
   effect: a memory that fired recently rests instead of repeating every turn.
4. **Rerank keep-line.** Threshold survivors are scored 0–1 by the
   cross-encoder on 5562; scores below `rerank_threshold` are dropped. Scores
   are typically **bimodal** (relevant cluster high, junk near 1e-5) — set the
   line in the gap, never as "percent relevance"; tune by eye in the GUI
   Probe. Server down / timeout → ships unreranked (degrade, never stall).
5. **Ship line.** Salience cost and gate ledger ("fired", windows opened) are
   charged AFTER the rerank cut — "fired" means the memory *actually reached
   the assistant's context*. A rerank-cut memory keeps its salience and its
   deterministic first-fire.

Contract notes:

- **Sampled-view disclosure:** when a memory was suppressed (gate/salience)
  AND another survived, the shipped block states that it is a sampled view.
  Zero memories AND zero Codex → pure pass-through (`""`, prompt untouched).
  Codex can ship alone in its own frame.
- **Forced recall** (`/force-activate-mem`, `/force-activate-codex` typed in
  Claude Code) ships gate- and salience-bypassed on the next normal message.
- **Oversized-input guard:** a prompt over `max_input_tokens` (tiktoken
  `cl100k_base`) skips retrieval entirely with an explicit "skipped" marker —
  never a silently-truncated embed. A low value is a legitimate philosophy
  choice: recall fires on short typed messages, not pasted blocks.
- **Clock physics:** with ALL scopes disabled, `recall()` early-returns before
  any tick — both the salience-recovery clock and the gate turn-counter
  FREEZE. Any one enabled scope resumes the single global tick.
- **Lexical sweep** (`lexical_sweep_enabled`) is a secondary weak-bonus path,
  default off.

## Lifecycle (boot / shutdown / crash recovery)

The hub's single lifecycle owner is the FastAPI **lifespan**.

- **Boot:** migration janitor → orphan-segment reap → `force_flush_indexes()`
  — the HNSW index is force-synced at boot and after every vector-writing
  curation op, so "restart to fix empty recall" is never the answer; if recall
  goes silently empty, that's a regression, not maintenance.
- **Shutdown (Ctrl-C / SIGTERM):** janitor + flush backstop, best-effort,
  per-step logged. Skipped entirely if a re-embed is in flight (never race a
  live worker; the next boot owns cleanup). `kill -9` / hard-stop skips
  teardown by architecture — **boot is the guarantee, shutdown is courtesy.**
- **Crash-recovery janitor:** a model re-embed (`/embed/config`) writes its
  temp roster to `migration_state.json` BEFORE creating any `mig-*` temp, and
  flips `phase: embed → commit` at the point of no return. The janitor touches
  ONLY manifest-listed temps: base scope exists → reap the possibly-partial
  temp; base scope MISSING (mid-commit crash) → the temp is a COMPLETE copy on
  the NEW model — **rename-recover** it. Unmanifested `mig-*` names are never
  touched (a real scope named `mig-anything` is structurally safe).
- **After a recovery:** `/health` → `index.boot_migration.recovered` is
  non-empty. The recovered scope is on the NEW model but `config.toml` still
  points at the old one (embed config persists only after a *successful*
  migration) — re-point the Connection tab. No re-embed needed. Until you do,
  the scope shows as unreadable in `/scopes` (listed with a `-1` count + error
  badge; still toggleable/deletable — one sick scope never kills the listing).

## The hook

[hook/user_prompt_submit.py](hook/user_prompt_submit.py) — stdlib-only, three-way routing:

1. `/force-activate-mem|codex …` → POST `/force` (arm; inject nothing)
2. any other `/command` → skip (no recall — the hook receives the literal
   command text, so a `/` prefix check can't go stale)
3. normal message → POST `/recall`, print `additionalContext`

**Graceful degrade is the law:** any failure — service down, timeout, bad
response — prints nothing and exits 0. A dead memory service must never break
the turn.

Wiring in `.claude/settings.json` (on Windows, wrap hooks in bash with
forward-slash paths):

```json
"hooks": {
  "UserPromptSubmit": [
    { "hooks": [ {
        "type": "command",
        "command": "bash '<repo>/hook/recall-stack.sh'",
        "timeout": 30
    } ] }
  ]
}
```

The wrapper should `exec` the env's `python.exe` **directly** (not
`conda run`) — the hook is stdlib-only, and skipping the conda wrapper saves
~1–2s on every message.

## Configuration

Copy [config.toml.example](config.toml.example) to `config.toml` and edit —
the example is the documented contract for every key (embed endpoint, tuning,
gate, floors, reranker, guard). Precedence: `RECALL_STACK_*` env var > file >
built-in defaults. Validation fails LOUD at startup, never a garbage boot.

**The write-through contract:** every runtime control in the GUI persists to
`config.toml` on change and the GUI hydrates from the file on boot. You should
never need to hand-edit the file — but if you do, your edits are respected at
the next boot. A control that only changed the live session would be a bug.

**Model swapping:** a corpus CANNOT mix embedding models — every scope is
stamped and the guard refuses cross-model queries. Swap via the Connection tab
(`/embed/config`), which re-embeds scope-by-scope through the atomic `mig-*`
temp path above. Re-calibrate `relevance_threshold` after any swap (distance
scales differ per model — use the Probe).

## Running

Python 3.12+. Create an env (conda or venv) from `requirements.txt`; the
pinned versions matter (`chromadb` in particular). Launch servers with the env
*activated* (not `conda run`, which orphans the real server from Ctrl-C and
skips graceful teardown).

**Embedder (5559):**

```powershell
$env:CUDA_VISIBLE_DEVICES = "1"   # multi-GPU: keep AI off the display card
llama-server --embeddings --pooling last `
  -m Qwen3-Embedding-4B-f16.gguf --host 127.0.0.1 --port 5559 -ngl 99 -c 4096
```

`--embeddings` is PLURAL (the singular boots chat mode and 501s every recall).
`--pooling last` is MANDATORY for Qwen3 — without it the server returns
silent garbage vectors. Keep `max_input_tokens` comfortably below `-c`.

**Hub (5560):**

```powershell
conda activate recall-stack
uvicorn src.api:app --host 127.0.0.1 --port 5560
```

**Web UI (5561):** `cd web && npm install`, then `npm run dev` (dev) or
`npm run build && npm run start` (prod). Tabs: Memories (curation, Gate/Floor
drawers), Codex, Controls (every runtime knob + Probe), Preview (user-turn
recall preview), Connection (embed endpoint + model migration). Details in
[web/README.md](web/README.md).

**Reranker (5562):** see [rerank-service/README.md](rerank-service/README.md)
— launch, GPU placement, wire format, failure posture.

**Seed the demo corpus and verify:**

```
python scripts/ingest_corpus.py --folder corpus/seeds --dry-run   # inspect
python scripts/ingest_corpus.py --folder corpus/seeds             # seed
curl http://127.0.0.1:5560/health
```

`/health` reports embed-server **readiness** (a real embedding POST, dim
asserted), not liveness — plus the index block (`boot_migration`, flush state).

## API surface (~50 endpoints, grouped)

| Group | Endpoints |
|-------|-----------|
| Recall & session | `/recall` `/force` `/reset-session` `/last-recall` `/health` |
| Scopes & memories | `/scopes` `/memories` `/seed` `/scope` `/scope/delete` `/scope/rename` `/scope/toggle` `/memory/edit` `/memory/meta` `/memory/move` `/memory/delete` |
| Codex | `/codex` `/seed-codex` `/codex/edit` `/codex/selective` `/codex/toggle` `/codex/delete` `/codex/index` (+ `delete` `rename` `index-toggle`) |
| Runtime controls (write-through) | `/threshold` `/floor-toggle` `/top-k` `/max-input-tokens` `/gate-toggle` `/gate-window` `/salience/set` `/sweep-toggle` `/rerank-toggle` `/rerank-threshold` `/rerank/config` `/chunk-config` |
| Diagnostics & probes | `/probe` `/gates` `/salience` `/rerank/test` `/rerank/test-connection` `/embed/test` `/chunk/preview` |
| Embed migration | `/embed/models` `/embed/config` `/embed/config/progress` |

`/probe` is the honest canary: per-hit effective threshold, floor resolution,
and gate state via the SAME resolvers production uses. It deliberately does
NOT model the salience dice or the rerank cut (disclaimed in the UI) — it
answers "would the vector+gate layers pass this", not "will it ship".

## Tests

```
python -m pytest tests/ --tb=short -q                 # full (needs 5559)
python -m pytest tests/ -m "not embed" --tb=short -q  # cold tier
```

Tests needing the live embedder carry the `embed` marker; everything else runs
cold, including the entire migration-janitor crash matrix. Coverage is opt-in
(`--cov=src --cov-report=term-missing`).

**The warning wall is known-cosmetic — do not re-triage.** Every pytest
warning (~196 full-suite) is ONE Chroma 1.4.1 deprecation (`legacy embedding
function config`: EF registration calls `name()` on the class; ours is an
instance method, so Chroma falls back to the fully-supported legacy format).
Pinned-safe; deliberately unfixed (fixing it changes the corpus's on-disk EF
identity for cosmetics). If chromadb is ever unpinned, this is line one of
that work — the warnings turning into hard failures is the designed tripwire.

Frontend: run `next build` before committing any `web/` change.

## Landmines (the short list)

1. `--embeddings` plural, or every recall 501s.
2. `--pooling last` for Qwen3 embeddings, or silent garbage vectors.
3. `chromadb==1.4.1` is pinned HARD (version instability is a known risk).
   The warning wall above is its tripwire.
4. Never mix embedding models in one corpus — the stamp guard refuses it;
   re-calibrate `relevance_threshold` per model.
5. Launch servers in the *activated* env, not `conda run` — Ctrl-C must reach
   the real process or lifespan teardown (VRAM free, flush, janitor) never runs.
6. Multi-GPU machines: AI services go on a non-display card
   (`CUDA_VISIBLE_DEVICES=...`).
7. A scope named `mig-*` is safe from the janitor (manifest-keyed, not
   name-keyed) — but don't name scopes that anyway.

## Corpus & curation conventions

- **Scopes are topics, not folders:** e.g. `project-notes`, `team-docs`,
  `reference`. Narrative prose and factual dossiers retrieve differently;
  keep them in separate scopes.
- **The opening sentence is the retrieval lever.** Vivid, specific first
  sentences out-rank dossier prose on conversational queries. Write the opener
  as the thing you'd want the query to land on.
- **Curate, don't bulk-dump.** One memory = one fact or one narrative beat.
  Oversized sources go through the chunker (`/chunk-config`, `/chunk/preview`).
- **Heavy payloads ride Codex, not memory bodies:** precise/long reference
  material (commands, paths, tables) lives behind memory-anchored Codex
  pointers, activated only when the anchor memory ships (or via
  `/force-activate-codex`). Keeping memory prose natural-language improves
  embedding quality; keeping syntax in Codex avoids semantic dilution.
- Per-memory gate/floor metadata is set in the GUI drawers; value-presence is
  the opt-in and `0` clears (a mode flip never erases dormant values).

## Security posture

Embedder, hub, and reranker bind loopback only — never expose them beyond
localhost. The web UI's bind is your choice (loopback by default; LAN if you
curate from other devices on a trusted network). Nothing in this stack should
ever be reachable from the internet.

## Repo layout

```
src/             the hub — api.py (endpoints + lifespan), recall.py (pipeline),
                 memory_store.py (Chroma + sidecars + migration), gate.py,
                 salience.py, codex_*.py, chunker.py, config*.py, clients
hook/            the Claude Code UserPromptSubmit client (stdlib-only)
rerank-service/  cross-encoder scorer — own process, own README
web/             Next.js curation UI (port 5561)
corpus/seeds/    fictional demo corpus (manifest + atomic seed files)
scripts/         corpus ingest + maintenance
tests/           pytest suite, marker-tiered (cold tier needs no live models)
config.toml.example   the documented config contract (copy → config.toml)
```
