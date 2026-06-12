/**
 * Zod schemas mirroring the recall-stack FastAPI responses.
 *
 * Invariant (Zod mirrors the backend in the same pass): these are kept in lockstep
 * with `src/api.py`. If an endpoint's shape changes, change it HERE too. The schemas
 * are the validation layer at the wire boundary — every fetch parses through them so a
 * backend drift surfaces as a clear parse error, not a silent `undefined` deep in a
 * component.
 */
import { z } from "zod";

/** GET /health */
export const HealthSchema = z.object({
  service: z.string(),
  embed_server: z.string(),
  embed_detail: z.string(),
  embed_url: z.string(),
  embed_model: z.string().default(""), // configured embedding model + dim
  embed_dim: z.number().default(0),
  scopes: z.array(z.string()),
  lexical_sweep: z.boolean(),
  relevance_threshold: z.number(), // runtime-mutable cosine relevance cutoff
  // Per-memory floor MASTER mode toggle (Global vs Per-Memory). Optional
  // so a pre-this-release service still parses; the card falls back to off.
  relevance_floor_enabled: z.boolean().default(false).optional(),
  max_distance: z.number(), // the cosine cutoff the threshold maps to
  top_k: z.number().default(5), // runtime-mutable recall breadth (per scope)
  salience: z.object({
    enabled: z.boolean(),
    floor: z.number(),
    decay: z.number(),
    recovery: z.number(),
    tracked: z.number(),
  }),
  force_pending: z.object({
    mem: z.number(),
    codex: z.number(),
  }),
  // In-flight corpus re-embed status (Connection-tab progress). Optional so a
  // pre-0.15.0 service still parses; the Connection view re-attaches its poll when
  // this reports status="running" (e.g. after a page reload mid-migration).
  reembed: z
    .object({
      status: z.string().default("idle"),
      done: z.number().default(0),
      total: z.number().default(0),
      scope: z.string().default(""),
      note: z.string().default(""),
      target_model: z.string().default(""),
    })
    .optional(),
  // Ingest-stage chunker knobs (Controls-tab steppers). Optional for the
  // same pre-0.16.0 back-compat reason.
  chunking: z
    .object({
      max_tokens: z.number().default(450),
      overlap: z.number().default(45),
    })
    .optional(),
  // Oversized-input recall guard threshold (Controls-tab stepper).
  // Optional so a pre-this-release service still parses; the card falls back to the
  // default when absent.
  max_input_tokens: z.number().default(3000).optional(),
  // Conditional-gate master switch + global default window + live state.
  // Optional so a pre-this-release service still parses; the Controls tab falls back
  // to disabled/default when absent.
  gate: z
    .object({
      enabled: z.boolean().default(false),
      default_window: z.number().default(5),
      turn: z.number().default(0),
      open_holds: z.number().default(0),
    })
    .optional(),
  // Reranker two-signal state (enabled intent + live reachable ping +
  // the live endpoint/threshold the Connection card hydrates from). Optional so a
  // pre-this-release service still parses; the card falls back to disabled/default
  // when absent. `warning` is non-null only on enabled-&&-!reachable.
  rerank: z
    .object({
      enabled: z.boolean().default(false),
      reachable: z.boolean().default(false),
      detail: z.string().default(""),
      base_url: z.string().default(""),
      model: z.string().default("default"),
      threshold: z.number().default(0.05),
      instruct_set: z.boolean().default(false),
      warning: z.string().nullable().default(null),
    })
    .optional(),
});
export type Health = z.infer<typeof HealthSchema>;

/** GET /scopes */
export const ScopesSchema = z.object({
  scopes: z.record(z.string(), z.number()),
  // Per-scope recall enable state ({name: bool}). Optional/defaulted so a
  // pre-this-release service (which omits it) still parses; the UI treats a missing
  // entry as enabled (matches the backend's absent-from-sidecar = enabled default).
  enabled: z.record(z.string(), z.boolean()).default({}),
  // Per-scope open errors ({name: message}). A scope present here is
  // listed-but-unreadable (count is the -1 sentinel): model mismatch after a healed
  // mid-commit recovery, index damage. Defaulted so an older service still parses.
  errors: z.record(z.string(), z.string()).default({}),
});

/** A memory as returned by GET /memories (MemoryStore.list_all shape). */
export const MemorySchema = z.object({
  id: z.string(),
  content: z.string(),
  metadata: z.object({
    enabled: z.boolean().optional().default(true),
    occurred: z.string().nullable().optional(),
    codex_refs: z.array(z.string()).optional().default([]),
    title: z.string().nullable().optional(), // curation label (row handle)
    report: z.string().nullable().optional(), // provenance (source/report no.)
    timestamp: z.string().optional(),
    source: z.string().optional(),
    // Conditional gate — surrogate identity + gate spec. mem_uid is the stable key
    // gate_on references (survives content edits). gate_on stores the TARGET memory's
    // uid; gate_window is the per-memory window length Y (the only per-memory dial; the
    // lead-in gap is fixed at 1, not stored as a knob). All optional (ungated default).
    // gate_min_gap may linger on legacy records — read-tolerated, ignored.
    mem_uid: z.string().optional(),
    gate_on: z.string().nullable().optional(),
    gate_window: z.number().nullable().optional(),
    gate_min_gap: z.number().nullable().optional(), // legacy/inert; not a control
    // The memory's own relevance floor (FLOOR semantics: recall judges
    // it against max(global, floor) when the master mode is on). Absent/null = no
    // floor (value-presence is the opt-in — no per-memory toggle; 0 clears).
    relevance_floor: z.number().nullable().optional(),
  }).loose(),
});
export type Memory = z.infer<typeof MemorySchema>;

export const MemoriesSchema = z.object({
  scope: z.string(),
  memories: z.array(MemorySchema),
});

/** A Codex entry as returned by GET /codex (enriched: content + inbound_refs). */
/** The four selective-key operators. Mirrors VALID_SELECTIVE_LOGIC. */
export const SelectiveLogicSchema = z.enum([
  "AND_ANY",
  "AND_ALL",
  "NOT_ANY",
  "NOT_ALL",
]);
export type SelectiveLogic = z.infer<typeof SelectiveLogicSchema>;

export const CodexEntrySchema = z.object({
  id: z.string(),
  content: z.string(),
  index: z.string(),
  enabled: z.boolean(),
  keywords: z.array(z.string()).default([]),
  // Selective (AND/NOT) sweep logic. Older records lack these → defaults
  // keep the entry primary-only, matching the backend's from_raw backward-compat.
  selective: z.boolean().default(false),
  secondary_keys: z.array(z.string()).default([]),
  selective_logic: SelectiveLogicSchema.default("AND_ANY"),
  inbound_refs: z.number().default(0),
});
export type CodexEntry = z.infer<typeof CodexEntrySchema>;

export const CodexSchema = z.object({
  // indexes: { indexName: { enabled: bool } } — the value is an OBJECT, not a bare
  // boolean (verified against the live /codex response). codex_store.indexes()
  // returns the per-index state dict so it can grow more fields later.
  indexes: z.record(z.string(), z.object({ enabled: z.boolean() })),
  entries: z.array(CodexEntrySchema),
});
export type CodexData = z.infer<typeof CodexSchema>;

/** GET /salience */
export const SalienceSchema = z.object({
  enabled: z.boolean(),
  // tracked: { id: salience } — only entries decayed below 1.0 appear
  tracked: z.record(z.string(), z.number()),
});
export type SalienceData = z.infer<typeof SalienceSchema>;

/** GET /gates — conditional-gate live state (mirrors /salience). */
export const GateWindowStatusSchema = z.object({
  open: z.boolean(),
  gate_on: z.string(),
  scope: z.string().optional(),
  mem_uid: z.string().nullable().optional(),
  a_fired_turn: z.number().optional(),
  window_start: z.number().optional(),
  window_end: z.number().optional(),
  current_turn: z.number().optional(),
  reason: z.string().optional(), // present when A never fired
  dangling: z.boolean().optional(), // gate_on points at a deleted memory (surface loudly)
});
export const GatesSchema = z.object({
  enabled: z.boolean(),
  default_window: z.number(),
  turn: z.number().optional(),
  last_fired: z.record(z.string(), z.number()).optional(), // {a_uid: turn}
  holds: z.record(z.string(), z.number()).optional(), // {a_uid: window_end} flatten holds
  gated_memories: z.array(GateWindowStatusSchema).default([]),
  note: z.string().optional(),
});
export type GatesData = z.infer<typeof GatesSchema>;

/** GET /last-recall */
export const LastRecallSchema = z.object({
  has_fired: z.boolean(),
  prompt: z.string(),
  block: z.string(),
  assembled: z.string(),
  note: z.string(),
});
export type LastRecall = z.infer<typeof LastRecallSchema>;

/** POST /threshold response (calibration control). */
export const ThresholdSchema = z.object({
  ok: z.boolean().default(true),
  threshold: z.number(),
  max_distance: z.number(),
  note: z.string().default(""),
});
export type ThresholdResp = z.infer<typeof ThresholdSchema>;

/** POST /top-k response (recall-breadth stepper). */
export const TopKSchema = z.object({
  ok: z.boolean().default(true),
  top_k: z.number(),
  note: z.string().default(""),
});
export type TopKResp = z.infer<typeof TopKSchema>;

/** POST /max-input-tokens response (oversized-input guard stepper). */
export const MaxInputTokensSchema = z.object({
  ok: z.boolean().default(true),
  max_input_tokens: z.number(),
  note: z.string().default(""),
});
export type MaxInputTokensResp = z.infer<typeof MaxInputTokensSchema>;

/** POST /chunk-config response (ingest chunker knobs). */
export const ChunkConfigSchema = z.object({
  ok: z.boolean().default(true),
  max_tokens: z.number(),
  overlap: z.number(),
  note: z.string().default(""),
});
export type ChunkConfigResp = z.infer<typeof ChunkConfigSchema>;

/** POST /chunk/preview response (the live-preview source). */
export const ChunkPreviewItemSchema = z.object({
  index: z.number(),
  tokens: z.number(),
  text: z.string(),
});
export const ChunkPreviewSchema = z.object({
  ok: z.boolean().default(true),
  count: z.number().default(0),
  total_tokens: z.number().default(0),
  max_tokens: z.number(),
  overlap: z.number(),
  chunks: z.array(ChunkPreviewItemSchema).default([]),
  note: z.string().default(""),
});
export type ChunkPreviewResp = z.infer<typeof ChunkPreviewSchema>;

/** POST /probe — raw cosine distances per hit + pass/cut at the live threshold. */
export const ProbeHitSchema = z.object({
  distance: z.number(),
  passes: z.boolean(),
  scope: z.string(),
  content: z.string(),
  // Floor mode — the bar this hit was actually judged against (max(global, floor)
  // under the floor mode, else the global) + the memory's own floor when one is
  // set and the mode is on. Optional/defaulted for pre-this-release back-compat.
  effective_threshold: z.number().default(0).optional(),
  floor: z.number().nullable().default(null).optional(),
  // Gate visibility — the gate layer's verdict on this hit: "closed" = production
  // would veto it this turn despite a vector PASS; null = ungated or gate master off.
  gate_state: z.enum(["open", "closed"]).nullable().default(null).optional(),
});
export const ProbeSchema = z.object({
  query: z.string(),
  threshold: z.number(),
  max_distance: z.number(),
  // Was the floor mode on when this probe ran? (drives the floor badges)
  floor_enabled: z.boolean().default(false).optional(),
  hits: z.array(ProbeHitSchema).default([]),
  note: z.string().default(""),
});
export type ProbeData = z.infer<typeof ProbeSchema>;
export type ProbeHit = z.infer<typeof ProbeHitSchema>;

/** POST /embed/test — candidate endpoint readiness probe (Connection tab). */
export const EmbedTestSchema = z.object({
  ok: z.boolean(),
  detail: z.string(),
  dim: z.number().nullable().optional(),
  base_url: z.string(),
  model: z.string(),
});
export type EmbedTestResp = z.infer<typeof EmbedTestSchema>;

/** GET /embed/models — what a candidate endpoint serves (dropdown source). */
export const EmbedModelInfoSchema = z.object({
  id: z.string(),
  dim: z.number().nullable().optional(),
  n_ctx: z.number().nullable().optional(),
});
export type EmbedModelInfo = z.infer<typeof EmbedModelInfoSchema>;

export const EmbedModelsSchema = z.object({
  ok: z.boolean(),
  base_url: z.string(),
  models: z.array(EmbedModelInfoSchema).default([]),
  note: z.string().default(""),
});
export type EmbedModelsResp = z.infer<typeof EmbedModelsSchema>;

/** POST /embed/config — live re-point + (model-change) corpus re-embed. */
export const EmbedConfigSchema = z.object({
  ok: z.boolean(),
  note: z.string().default(""),
  // "applied" = fully live now (instant path); "running" = background re-embed
  // started, poll /embed/config/progress. "" on blocked/invalid calls.
  status: z.string().default(""),
  requires_confirm: z.boolean().default(false),
  scopes: z.number().default(0),
  memories: z.number().default(0),
  populated: z.number().default(0),
  base_url: z.string().default(""),
  model: z.string().default(""),
  embed_dim: z.number().default(0),
  migrated: z.boolean().default(false),
  config_backup: z.string().default(""),
});
export type EmbedConfigResp = z.infer<typeof EmbedConfigSchema>;

/** GET /embed/config/progress — live state of the background re-embed. */
export const EmbedProgressSchema = z.object({
  status: z.string().default("idle"), // idle | running | done | error
  done: z.number().default(0),
  total: z.number().default(0),
  scope: z.string().default(""),
  note: z.string().default(""),
  target_model: z.string().default(""),
});
export type EmbedProgressResp = z.infer<typeof EmbedProgressSchema>;

/** POST /rerank-threshold response (the keep-line pickiness dial). */
export const RerankThresholdSchema = z.object({
  ok: z.boolean().default(true),
  threshold: z.number(),
  note: z.string().default(""),
});
export type RerankThresholdResp = z.infer<typeof RerankThresholdSchema>;

/** POST /rerank/config response (Connection-tab re-point, no re-embed). */
export const RerankConfigSchema = z.object({
  ok: z.boolean(),
  note: z.string().default(""),
  base_url: z.string().default(""),
  model: z.string().default("default"),
  reachable: z.boolean().default(false),
  detail: z.string().default(""),
});
export type RerankConfigResp = z.infer<typeof RerankConfigSchema>;

/** POST /rerank/test-connection — on-demand readiness ping of a CANDIDATE rerank
 *  endpoint (the "Test Connection" button, test-before-apply, twin of
 *  EmbedTestSchema). ok = model loaded & ready at the typed URL. */
export const RerankPingSchema = z.object({
  ok: z.boolean(),
  detail: z.string(),
  base_url: z.string(),
});
export type RerankPingResp = z.infer<typeof RerankPingSchema>;

/** POST /rerank/test — the score-board Probe (threshold-tuning tool). */
export const RerankTestHitSchema = z.object({
  score: z.number(),
  passes: z.boolean(),
  scope: z.string().default(""),
  content: z.string(),
});
export const RerankTestSchema = z.object({
  ok: z.boolean(),
  query: z.string(),
  threshold: z.number(),
  hits: z.array(RerankTestHitSchema).default([]),
  note: z.string().default(""),
});
export type RerankTestResp = z.infer<typeof RerankTestSchema>;
export type RerankTestHit = z.infer<typeof RerankTestHitSchema>;

/** Generic OkResponse from POST mutation endpoints. */
export const OkSchema = z.object({
  ok: z.boolean(),
  id: z.string().nullable().optional(),
  note: z.string().default(""),
});
export type Ok = z.infer<typeof OkSchema>;
