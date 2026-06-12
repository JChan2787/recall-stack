/**
 * Typed client for the recall-stack FastAPI service.
 *
 * Every response is parsed through its Zod schema (schemas.ts) at the wire boundary,
 * so a backend drift surfaces as a clear parse error instead of an `undefined` deep
 * in a component. The service is loopback-only (CORS allow-all, single user); the
 * base URL is configurable via NEXT_PUBLIC_RECALL_URL for the rare non-default port.
 */
import { z } from "zod";
import {
  ChunkConfigSchema,
  ChunkPreviewSchema,
  CodexSchema,
  EmbedConfigSchema,
  EmbedModelsSchema,
  EmbedProgressSchema,
  EmbedTestSchema,
  GatesSchema,
  HealthSchema,
  LastRecallSchema,
  MaxInputTokensSchema,
  MemoriesSchema,
  OkSchema,
  ProbeSchema,
  RerankConfigSchema,
  RerankPingSchema,
  RerankTestSchema,
  RerankThresholdSchema,
  SalienceSchema,
  ScopesSchema,
  ThresholdSchema,
  TopKSchema,
  type ChunkConfigResp,
  type ChunkPreviewResp,
  type CodexData,
  type EmbedConfigResp,
  type EmbedModelsResp,
  type EmbedProgressResp,
  type EmbedTestResp,
  type GatesData,
  type Health,
  type LastRecall,
  type Memory,
  type Ok,
  type ProbeData,
  type RerankConfigResp,
  type RerankPingResp,
  type RerankTestResp,
  type RerankThresholdResp,
  type SalienceData,
  type MaxInputTokensResp,
  type ThresholdResp,
  type TopKResp,
} from "./schemas";

const SeedMemResp = z.object({ id: z.string(), scope: z.string() });
const SeedCodexResp = z.object({ id: z.string(), index: z.string() });

const BASE =
  process.env.NEXT_PUBLIC_RECALL_URL?.replace(/\/$/, "") || "http://127.0.0.1:5560";

async function getJson<T>(path: string, schema: { parse: (d: unknown) => T }): Promise<T> {
  const res = await fetch(`${BASE}${path}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`GET ${path} → ${res.status}`);
  return schema.parse(await res.json());
}

async function postJson<T>(
  path: string,
  body: unknown,
  schema: { parse: (d: unknown) => T },
): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    // Surface FastAPI's `detail` (e.g. the conditional-gate referential-integrity
    // reject: "gate_on references unknown mem_uid …") instead of a bare status
    // code — a gate rejection must reach the user legibly, never silently.
    let detail = "";
    try {
      const j = await res.json();
      detail = typeof j?.detail === "string" ? `: ${j.detail}` : "";
    } catch {
      /* non-JSON error body — fall back to the status line */
    }
    throw new Error(`POST ${path} → ${res.status}${detail}`);
  }
  return schema.parse(await res.json());
}

export const api = {
  baseUrl: BASE,

  // ── inspection ──────────────────────────────────────────────────────────
  health: () => getJson("/health", HealthSchema) as Promise<Health>,
  scopes: () => getJson("/scopes", ScopesSchema),
  createScope: (b: { name: string }) =>
    postJson("/scope", b, OkSchema) as Promise<Ok>,
  // Scope group management: delete-with-children + rename.
  deleteScope: (b: { name: string }) =>
    postJson("/scope/delete", b, OkSchema) as Promise<Ok>,
  renameScope: (b: { old: string; new: string }) =>
    postJson("/scope/rename", b, OkSchema) as Promise<Ok>,
  // Per-scope recall enable gate (store-resident, no restart).
  toggleScope: (b: { name: string; enabled: boolean }) =>
    postJson("/scope/toggle", b, OkSchema) as Promise<Ok>,
  codex: () => getJson("/codex", CodexSchema) as Promise<CodexData>,
  salience: () => getJson("/salience", SalienceSchema) as Promise<SalienceData>,
  // Conditional-gate live state (open windows, holds, gated memories).
  gates: () => getJson("/gates", GatesSchema) as Promise<GatesData>,
  lastRecall: () => getJson("/last-recall", LastRecallSchema) as Promise<LastRecall>,

  memories: (scope: string) =>
    getJson(`/memories?scope=${encodeURIComponent(scope)}`, MemoriesSchema).then(
      (d) => d.memories as Memory[],
    ),

  // ── memory CRUD ─────────────────────────────────────────────────────────
  seedMemory: (b: {
    scope: string;
    content: string;
    occurred?: string | null;
    codex_refs?: string[] | null;
    title?: string | null;
    report?: string | null;
  }) => postJson("/seed", b, SeedMemResp),

  memoryEdit: (b: { scope: string; id: string; content: string }) =>
    postJson("/memory/edit", b, OkSchema) as Promise<Ok>,

  memoryMeta: (b: {
    scope: string;
    id: string;
    enabled?: boolean | null;
    occurred?: string | null;
    codex_refs?: string[] | null;
    title?: string | null;
    report?: string | null;
    // Conditional-gate spec (gate_on + window Y only). gate_on: a target mem_uid
    // sets the gate, "" clears it. gate_window: the per-memory window length (the
    // only dial); 0 CLEARS the override → inherit the global (the floor's
    // 0-clears idiom). null/undefined = untouched. The lead-in gap is fixed at 1.
    gate_on?: string | null;
    gate_window?: number | null;
    // Per-memory relevance floor: (0, 1] sets, 0 CLEARS (the max() identity — a
    // float has no "" sentinel), null/undefined = untouched.
    relevance_floor?: number | null;
  }) => postJson("/memory/meta", b, OkSchema) as Promise<Ok>,

  memoryMove: (b: { src_scope: string; id: string; dst_scope: string }) =>
    postJson("/memory/move", b, OkSchema) as Promise<Ok>,

  memoryDelete: (b: { scope: string; id: string }) =>
    postJson("/memory/delete", b, OkSchema) as Promise<Ok>,

  // ── codex CRUD ──────────────────────────────────────────────────────────
  seedCodex: (b: {
    id: string;
    content: string;
    index?: string;
    enabled?: boolean;
    keywords?: string[];
    selective?: boolean;
    secondary_keys?: string[];
    selective_logic?: string;
  }) => postJson("/seed-codex", b, SeedCodexResp),

  // Set an entry's selective (AND/NOT) sweep logic.
  codexSelective: (b: {
    id: string;
    selective: boolean;
    secondary_keys?: string[];
    selective_logic?: string;
  }) => postJson("/codex/selective", b, OkSchema) as Promise<Ok>,

  codexEdit: (b: {
    id: string;
    content?: string | null;
    keywords?: string[] | null;
    index?: string | null;
  }) => postJson("/codex/edit", b, OkSchema) as Promise<Ok>,

  codexToggle: (b: { id: string; enabled: boolean }) =>
    postJson("/codex/toggle", b, OkSchema) as Promise<Ok>,

  codexIndexToggle: (b: { index: string; enabled: boolean }) =>
    postJson("/codex/index-toggle", b, OkSchema) as Promise<Ok>,

  codexCreateIndex: (b: { name: string }) =>
    postJson("/codex/index", b, OkSchema) as Promise<Ok>,
  // Index group management: delete-with-children + rename.
  codexDeleteIndex: (b: { name: string }) =>
    postJson("/codex/index/delete", b, OkSchema) as Promise<Ok>,
  codexRenameIndex: (b: { old: string; new: string }) =>
    postJson("/codex/index/rename", b, OkSchema) as Promise<Ok>,

  codexDelete: (b: { id: string }) =>
    postJson("/codex/delete", b, OkSchema) as Promise<Ok>,

  // ── salience + sweep ────────────────────────────────────────────────────
  salienceSet: (b: { id: string; salience: number }) =>
    postJson("/salience/set", b, OkSchema) as Promise<Ok>,

  sweepToggle: (b: { enabled: boolean }) =>
    postJson("/sweep-toggle", b, OkSchema) as Promise<Ok>,

  // ── conditional gate (master switch + global default window) ──────────────
  gateToggle: (b: { enabled: boolean }) =>
    postJson("/gate-toggle", b, OkSchema) as Promise<Ok>,
  setGateWindow: (b: { gate_window: number }) =>
    postJson("/gate-window", b, OkSchema) as Promise<Ok>,

  // ── threshold calibration ─────────────────────────────────────────────────
  setThreshold: (b: { threshold: number }) =>
    postJson("/threshold", b, ThresholdSchema) as Promise<ThresholdResp>,

  // ── per-memory floor MASTER mode (Global vs Per-Memory thresholds) ────────
  floorToggle: (b: { enabled: boolean }) =>
    postJson("/floor-toggle", b, OkSchema) as Promise<Ok>,

  // ── recall breadth ─────────────────────────────────────────────────────────
  setTopK: (b: { top_k: number }) =>
    postJson("/top-k", b, TopKSchema) as Promise<TopKResp>,

  // ── oversized-input recall guard ───────────────────────────────────────────
  setMaxInputTokens: (b: { max_input_tokens: number }) =>
    postJson("/max-input-tokens", b, MaxInputTokensSchema) as Promise<MaxInputTokensResp>,

  // ── ingest chunking ─────────────────────────────────────────────────────────
  setChunkConfig: (b: { max_tokens: number; overlap: number }) =>
    postJson("/chunk-config", b, ChunkConfigSchema) as Promise<ChunkConfigResp>,

  chunkPreview: (b: { text: string; max_tokens?: number; overlap?: number }) =>
    postJson("/chunk/preview", b, ChunkPreviewSchema) as Promise<ChunkPreviewResp>,

  probe: (b: { query: string; top_k?: number }) =>
    postJson("/probe", b, ProbeSchema) as Promise<ProbeData>,

  // ── reranker: toggle / threshold / re-point / score-board probe ────────────
  rerankToggle: (b: { enabled: boolean }) =>
    postJson("/rerank-toggle", b, OkSchema) as Promise<Ok>,

  setRerankThreshold: (b: { threshold: number }) =>
    postJson("/rerank-threshold", b, RerankThresholdSchema) as Promise<RerankThresholdResp>,

  rerankConfig: (b: { base_url: string; model?: string; instruct?: string }) =>
    postJson("/rerank/config", b, RerankConfigSchema) as Promise<RerankConfigResp>,

  // test-before-apply: ping the TYPED rerank URL's readiness (model_loaded) without
  // committing it — the "Test Connection" button, twin of embedTest.
  rerankPing: (b: { base_url: string }) =>
    postJson("/rerank/test-connection", b, RerankPingSchema) as Promise<RerankPingResp>,

  rerankTest: (b: { query: string; documents?: string[]; top_k?: number }) =>
    postJson("/rerank/test", b, RerankTestSchema) as Promise<RerankTestResp>,

  // ── embedding endpoint: test + live re-point (Connection tab) ──────────────
  embedTest: (b: { base_url: string; model?: string; expected_dim?: number }) =>
    postJson("/embed/test", b, EmbedTestSchema) as Promise<EmbedTestResp>,

  embedModels: (baseUrl: string) =>
    getJson(
      `/embed/models?base_url=${encodeURIComponent(baseUrl)}`,
      EmbedModelsSchema,
    ) as Promise<EmbedModelsResp>,

  embedConfig: (b: {
    base_url: string;
    model: string;
    embed_dim: number;
    confirm?: boolean;
  }) => postJson("/embed/config", b, EmbedConfigSchema) as Promise<EmbedConfigResp>,

  // Poll the background re-embed — the Connection-tab progress bar reads this.
  embedProgress: () =>
    getJson("/embed/config/progress", EmbedProgressSchema) as Promise<EmbedProgressResp>,
};
