"use client";
/**
 * Connection view — test + live re-point of the embedding endpoint.
 *
 * The service embeds every memory + query by POSTing to an OpenAI /v1/embeddings
 * -compatible server (default llama.cpp on 127.0.0.1:5559). This tab lets the user
 * point it at a DIFFERENT server/model without editing files or restarting.
 *
 * Two actions:
 *   - Test Connection → POST /embed/test: probes the typed endpoint (real embed POST,
 *     reports embed-mode-vs-chat-mode + the dimension). Touches nothing.
 *   - Apply → POST /embed/config: re-points the RUNNING service. If the MODEL changes
 *     and there's a populated corpus, the whole corpus is re-embedded onto the new
 *     model (atomic temp-swap, server-side) — gated behind type-to-confirm here, since
 *     it deletes-and-rebuilds the existing vectors. On success it also persists to
 *     config.toml (backup-first) so it survives a restart.
 *
 * Fields prefill from /health (the live endpoint). Same-model URL changes apply
 * instantly (no re-embed); model changes show the re-embed confirm gate.
 */
import { useEffect, useRef, useState } from "react";
import { Plug, FlaskConical, CheckCircle2, XCircle, AlertTriangle, Save, RefreshCw, Loader2, Scissors, Minus, Plus } from "lucide-react";
import { useStore } from "@/lib/store";
import { api } from "@/lib/api";
import type { ChunkPreviewResp, EmbedModelInfo, EmbedProgressResp, EmbedTestResp } from "@/lib/schemas";
import { Badge, Button, Card, IconButton, Input, Select, Textarea } from "./ui";
import { RerankCard } from "./RerankCard";

export function ConnectionView() {
  const health = useStore((s) => s.health);
  const refreshHealth = useStore((s) => s.refreshHealth);
  const refreshAll = useStore((s) => s.refreshAll);
  const toast = useStore((s) => s.toast);

  // Form fields — seeded from the live endpoint.
  const [baseUrl, setBaseUrl] = useState("");
  const [model, setModel] = useState("");
  const [dim, setDim] = useState("");

  // Model list fetched from the server's /v1/models (the dropdown source). When this
  // is non-empty, Model is a SELECT of what the server serves and Dimension auto-fills
  // from the chosen model's n_embd. When it's empty/unreachable, we fall back to
  // free-text + manual dim (a server that doesn't implement /v1/models).
  const [models, setModels] = useState<EmbedModelInfo[]>([]);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [modelsNote, setModelsNote] = useState("");

  // Test result (verbatim from the probe).
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<EmbedTestResp | null>(null);

  // Apply state + the type-to-confirm gate for a model change.
  const [applying, setApplying] = useState(false);
  const [confirm, setConfirm] = useState<{
    memories: number;
    populated: number;
    typed: string;
  } | null>(null);

  // Background re-embed progress. Non-null while a migration runs (or has
  // just finished) — drives the live done/total bar. The poll interval is held in a
  // ref so we can clear it on done/error/unmount.
  const [progress, setProgress] = useState<EmbedProgressResp | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  function stopPolling() {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }

  // Poll /embed/config/progress until the worker reports done|error. Started by
  // apply() when the server returns status="running".
  function startPolling() {
    stopPolling();
    pollRef.current = setInterval(async () => {
      try {
        const p = await api.embedProgress();
        setProgress(p);
        if (p.status === "done" || p.status === "error") {
          stopPolling();
          setApplying(false);
          toast(p.status === "done" ? "ok" : "error", p.note || p.status);
          if (p.status === "done") {
            setConfirm(null);
            setTestResult(null);
            await refreshAll(); // health (new endpoint) + scopes (re-embedded)
          }
        }
      } catch (e) {
        // A transient poll failure shouldn't kill the whole bar; the next tick
        // retries. Only a hard, repeated failure matters — surface it and stop.
        stopPolling();
        setApplying(false);
        toast("error", `progress poll: ${(e as Error).message}`);
      }
    }, 500);
  }

  // Clean up the interval if the user leaves the tab mid-migration. (The worker keeps
  // running server-side; re-entering the tab can re-attach via the resume effect.)
  useEffect(() => stopPolling, []);

  // On mount / health refresh: if /health reports a re-embed ALREADY in flight,
  // re-attach the poll so the bar resumes instead of silently dropping a running
  // migration. This fires whenever a fresh /health lands with reembed.status=
  // "running" (the worker keeps going server-side regardless; this just re-binds the
  // visual). If health isn't re-fetched while away, the bar won't auto-resume — but
  // the migration still completes and the new model shows on the next health refresh.
  useEffect(() => {
    const r = health?.reembed;
    if (r?.status === "running" && !pollRef.current) {
      setProgress(r);
      setApplying(true);
      startPolling();
    }
  }, [health?.reembed?.status]); // eslint-disable-line react-hooks/exhaustive-deps

  // Seed the form from /health once it loads (and whenever the live endpoint changes
  // under us — e.g. after a successful Apply refreshes health).
  useEffect(() => {
    if (!health) return;
    setBaseUrl(health.embed_url || "");
    setModel(health.embed_model || "");
    setDim(health.embed_dim ? String(health.embed_dim) : "");
  }, [health?.embed_url, health?.embed_model, health?.embed_dim]); // eslint-disable-line react-hooks/exhaustive-deps

  // Fetch the model list for whatever address is in the Server field. Called on
  // mount (once health seeds the URL) and on the Server field's blur / refresh.
  // Auto-selects + auto-fills the dim when there's exactly one model (the llama.cpp
  // case) OR when the current model isn't in the returned list.
  async function loadModels(url: string) {
    if (!/^https?:\/\//.test(url.trim())) {
      setModels([]);
      setModelsNote("");
      return;
    }
    setModelsLoading(true);
    try {
      const r = await api.embedModels(url.trim());
      setModels(r.models);
      setModelsNote(r.ok ? "" : r.note);
      if (r.models.length) {
        // If the live/selected model isn't among them, snap to the first served one.
        const cur = r.models.find((m) => m.id === model);
        const pick = cur ?? r.models[0];
        if (!cur) setModel(pick.id);
        if (pick.dim) setDim(String(pick.dim));
      }
    } catch {
      setModels([]);
      setModelsNote("could not reach /v1/models — enter the model manually");
    } finally {
      setModelsLoading(false);
    }
  }

  // Load the model list once the server address is first seeded from health.
  const didInitModels = useRef(false);
  useEffect(() => {
    if (!didInitModels.current && baseUrl) {
      didInitModels.current = true;
      loadModels(baseUrl);
    }
  }, [baseUrl]); // eslint-disable-line react-hooks/exhaustive-deps

  // When the user picks a different model from the dropdown, auto-fill its dimension.
  function pickModel(id: string) {
    setModel(id);
    const m = models.find((x) => x.id === id);
    if (m?.dim) setDim(String(m.dim));
  }

  const usingDropdown = models.length > 0;

  const dimNum = parseInt(dim, 10);
  const fieldsValid =
    /^https?:\/\//.test(baseUrl.trim()) && model.trim().length > 0 && dimNum > 0;

  // The live endpoint, for the "changed?" hints.
  const liveUrl = health?.embed_url ?? "";
  const liveModel = health?.embed_model ?? "";
  const liveDim = health?.embed_dim ?? 0;
  const modelChanged = model.trim() !== liveModel;
  const anyChange =
    baseUrl.trim() !== liveUrl || modelChanged || dimNum !== liveDim;

  async function test() {
    if (!fieldsValid) return;
    setTesting(true);
    setTestResult(null);
    try {
      const r = await api.embedTest({
        base_url: baseUrl.trim(),
        model: model.trim(),
        expected_dim: dimNum,
      });
      setTestResult(r);
    } catch (e) {
      toast("error", `test: ${(e as Error).message}`);
    } finally {
      setTesting(false);
    }
  }

  // Apply. First call without confirm; if the server asks for confirmation (model
  // change + populated corpus), open the type-to-confirm gate and stop. The gate's
  // own button calls applyConfirmed().
  async function apply(withConfirm: boolean) {
    if (!fieldsValid) return;
    setApplying(true);
    try {
      const r = await api.embedConfig({
        base_url: baseUrl.trim(),
        model: model.trim(),
        embed_dim: dimNum,
        confirm: withConfirm,
      });
      if (r.requires_confirm) {
        setConfirm({ memories: r.memories, populated: r.populated, typed: "" });
        setApplying(false);
        return;
      }
      // Background re-embed started: keep `applying` true, seed the bar, and
      // poll until done|error. The HTTP request itself already returned — no timeout
      // can strand the migration. Do NOT clear applying here; the poller owns it.
      if (r.ok && r.status === "running") {
        setConfirm(null); // the bar takes over from the type-to-confirm card
        setProgress({
          status: "running",
          done: 0,
          total: r.memories,
          scope: "",
          note: r.note,
          target_model: r.model,
        });
        startPolling();
        return;
      }
      // Instant path (same-model URL swap / empty corpus): applied synchronously.
      toast(r.ok ? "ok" : "error", r.note || (r.ok ? "applied" : "failed"));
      if (r.ok) {
        setConfirm(null);
        setTestResult(null);
        await refreshAll(); // health (new endpoint) + scopes + everything
      }
      setApplying(false);
    } catch (e) {
      toast("error", `apply: ${(e as Error).message}`);
      setApplying(false);
    }
  }

  return (
    <div className="space-y-5">
      <Card className="space-y-4">
        <div className="flex items-center gap-2">
          <Plug size={16} className="text-accent" />
          <h3 className="text-sm font-semibold">Embedding endpoint</h3>
          <div className="flex-1" />
          {health && (
            <Badge tone={health.embed_server === "ready" ? "ok" : "warn"}>
              {health.embed_server === "ready" ? "live: ready" : "live: not ready"}
            </Badge>
          )}
        </div>

        <p className="text-xs text-fg-muted">
          The OpenAI <code className="rounded bg-surface-2 px-1">/v1/embeddings</code>
          -compatible server that embeds every memory and query (llama.cpp, LM Studio,
          vLLM, Ollama, or OpenAI). Change it here — no file edit, no restart. The
          running service currently uses{" "}
          <code className="rounded bg-surface-2 px-1">{liveModel || "?"}</code> @{" "}
          <code className="rounded bg-surface-2 px-1">{liveUrl || "?"}</code> (dim {liveDim || "?"}).
        </p>

        {/* fields */}
        <div className="space-y-3">
          <Field label="Server address">
            <div className="flex gap-2">
              <Input
                value={baseUrl}
                onChange={(e) => setBaseUrl(e.target.value)}
                onBlur={() => loadModels(baseUrl)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") loadModels(baseUrl);
                }}
                placeholder="http://127.0.0.1:5559"
                spellCheck={false}
                className="font-mono"
              />
              <IconButton
                onClick={() => loadModels(baseUrl)}
                title="Re-fetch the model list (/v1/models)"
                disabled={modelsLoading}
              >
                <RefreshCw size={15} className={modelsLoading ? "animate-spin" : ""} />
              </IconButton>
            </div>
          </Field>
          <div className="flex gap-3">
            <Field label="Model" className="flex-1">
              {usingDropdown ? (
                <Select
                  value={model}
                  onChange={(e) => pickModel(e.target.value)}
                  className="w-full font-mono"
                >
                  {/* If the live model isn't among the served list, show it too so the
                      select isn't blank — but the served ones are the real choices. */}
                  {!models.some((m) => m.id === model) && model && (
                    <option value={model}>{model} (not served here)</option>
                  )}
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.id}
                      {m.dim ? ` · ${m.dim}d` : ""}
                    </option>
                  ))}
                </Select>
              ) : (
                <Input
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                  placeholder="snowflake-arctic-embed-l-v2.0"
                  spellCheck={false}
                  className="font-mono"
                />
              )}
            </Field>
            <Field label="Dimension" className="w-32">
              <Input
                type="number"
                min={1}
                value={dim}
                onChange={(e) => setDim(e.target.value)}
                placeholder="1024"
                readOnly={usingDropdown && !!models.find((m) => m.id === model)?.dim}
                title={
                  usingDropdown && models.find((m) => m.id === model)?.dim
                    ? "auto-filled from the model the server reports"
                    : undefined
                }
                className={
                  "text-center font-mono " +
                  (usingDropdown && models.find((m) => m.id === model)?.dim
                    ? "opacity-70"
                    : "")
                }
              />
            </Field>
          </div>
          {/* model-source hint */}
          <p className="text-xs text-fg-muted">
            {modelsLoading ? (
              "fetching /v1/models…"
            ) : usingDropdown ? (
              <>
                Model + dimension auto-detected from the server&apos;s{" "}
                <code className="rounded bg-surface-2 px-1">/v1/models</code> —
                {models.length === 1
                  ? " one model served, locked in."
                  : ` ${models.length} models served, pick one.`}
              </>
            ) : (
              <span className="text-warn">
                {modelsNote || "server didn't report /v1/models"} — enter the model
                name and dimension by hand.
              </span>
            )}
          </p>
        </div>

        {/* actions */}
        <div className="flex items-center gap-2">
          <Button variant="outline" onClick={test} disabled={!fieldsValid || testing}>
            <FlaskConical size={14} />
            {testing ? "Testing…" : "Test Connection"}
          </Button>
          <Button
            variant="primary"
            onClick={() => apply(false)}
            disabled={!fieldsValid || applying || !anyChange}
            title={!anyChange ? "Nothing changed from the live endpoint" : undefined}
          >
            <Save size={14} />
            {applying ? "Applying…" : "Apply"}
          </Button>
          {modelChanged && model.trim() && !progress && (
            <span className="flex items-center gap-1 text-xs text-warn">
              <AlertTriangle size={13} /> model change → re-embeds the corpus
            </span>
          )}
        </div>

        {/* background re-embed progress — a real done/total bar so a big
            corpus migration doesn't look frozen. Driven by /embed/config/progress. */}
        {progress && progress.status !== "idle" && (
          <ReembedProgress progress={progress} onDismiss={() => setProgress(null)} />
        )}

        {/* test result — verbatim probe detail */}
        {testResult && (
          <div
            className={
              "flex items-start gap-2 rounded-lg border p-2.5 text-sm " +
              (testResult.ok
                ? "border-ok/40 bg-ok/5"
                : "border-danger/40 bg-danger/5")
            }
          >
            {testResult.ok ? (
              <CheckCircle2 size={16} className="mt-0.5 shrink-0 text-ok" />
            ) : (
              <XCircle size={16} className="mt-0.5 shrink-0 text-danger" />
            )}
            <div className="min-w-0">
              <p className={testResult.ok ? "font-medium text-ok" : "font-medium text-danger"}>
                {testResult.ok ? "Endpoint ready" : "Endpoint not usable"}
              </p>
              <p className="mt-0.5 break-words text-fg-muted">{testResult.detail}</p>
            </div>
          </div>
        )}
      </Card>

      {/* type-to-confirm gate — only when a model change will re-embed a corpus */}
      {confirm && (
        <Card className="space-y-3 border-danger/40">
          <div className="flex items-center gap-2">
            <AlertTriangle size={16} className="text-danger" />
            <h3 className="text-sm font-semibold text-danger">Confirm corpus re-embed</h3>
          </div>
          <p className="text-xs text-fg-muted">
            Switching to <code className="rounded bg-surface-2 px-1">{model.trim()}</code>{" "}
            re-embeds{" "}
            <strong className="text-fg">
              {confirm.memories} memor{confirm.memories === 1 ? "y" : "ies"}
            </strong>{" "}
            across{" "}
            <strong className="text-fg">
              {confirm.populated} scope{confirm.populated === 1 ? "" : "s"}
            </strong>{" "}
            onto the new model and deletes the old vectors. Your memory <em>text</em> is
            preserved; only the embeddings change. The migration is atomic — if the new
            endpoint fails partway, your corpus is left untouched on the current model.
            Type{" "}
            <code className="rounded bg-surface-2 px-1 text-fg">re-embed</code> to proceed.
          </p>
          <div className="flex items-center gap-2">
            <Input
              value={confirm.typed}
              onChange={(e) => setConfirm({ ...confirm, typed: e.target.value })}
              placeholder="re-embed"
              className="max-w-xs font-mono"
              autoFocus
            />
            <Button
              variant="danger"
              onClick={() => apply(true)}
              disabled={confirm.typed.trim() !== "re-embed" || applying}
            >
              {applying ? "Re-embedding…" : "Re-embed & apply"}
            </Button>
            <Button variant="ghost" onClick={() => setConfirm(null)} disabled={applying}>
              Cancel
            </Button>
          </div>
        </Card>
      )}

      {/* Ingest chunking — knobs + live preview. Lives on the Connection
          tab because it's an INGEST-time concern (how data is shaped before it's
          embedded), the same family as the endpoint/model controls above — not a
          recall-time dial like sweep/threshold/top-K. */}
      <ChunkingCard />

      {/* The optional reranker pass. An endpoint-family control (its own
          hand-launched server, like the embed endpoint above), so it lives on the
          Connection tab. Toggle + re-point + keep-line slider + score-board probe,
          all write-through to the config file and hydrated from /health.rerank. */}
      <RerankCard />
    </div>
  );
}

/**
 * Ingest chunking. The cutter that runs at STORE time — splits a
 * prose memory to a sane token size before it's embedded (a too-big chunk truncates
 * silently at the embed cap and dilutes). It belongs on the Connection tab: same
 * ingest-time family as the embedding endpoint/model above. Two runtime knobs
 * (boot-frozen-flag-freed, like top-K / threshold):
 *   - max tokens : per-chunk approximate token cap (tiktoken cl100k_base). Leave
 *     headroom under the embed server's real context cap.
 *   - overlap    : tokens carried across a FORCED window cut (seam-insurance);
 *     ignored on natural-boundary splits.
 * A live PREVIEW shows how a pasted blob would split RIGHT NOW (atomic stays one
 * chunk; oversized splits, each with its token count) — a curation aid: paste a
 * draft, see whether it stays atomic or fragments, and where. No embed, no store
 * write — pure preview.
 */
const CHUNK_MAX_FLOOR = 8;
const CHUNK_MAX_CEIL = 2000;

function ChunkingCard() {
  const health = useStore((s) => s.health);
  const refreshHealth = useStore((s) => s.refreshHealth);
  const run = useStore((s) => s.run);
  const toast = useStore((s) => s.toast);

  const serverMax = health?.chunking?.max_tokens ?? 450;
  const serverOverlap = health?.chunking?.overlap ?? 45;

  const [maxTokens, setMaxTokens] = useState(serverMax);
  const [overlap, setOverlap] = useState(serverOverlap);
  const [maxText, setMaxText] = useState(String(serverMax));
  const [ovText, setOvText] = useState(String(serverOverlap));

  // Re-sync from the server when it changes under us.
  useEffect(() => {
    setMaxTokens(serverMax);
    setMaxText(String(serverMax));
  }, [serverMax]);
  useEffect(() => {
    setOverlap(serverOverlap);
    setOvText(String(serverOverlap));
  }, [serverOverlap]);

  // Commit knobs. Overlap is constrained to < maxTokens (the windowing invariant);
  // the backend clamps too, but mirror it here so the UI never shows an illegal pair.
  function commitMax(v: number) {
    const m = Math.max(CHUNK_MAX_FLOOR, Math.min(CHUNK_MAX_CEIL, Math.round(v)));
    const ov = Math.min(overlap, m - 1);
    setMaxTokens(m);
    setMaxText(String(m));
    setOverlap(ov);
    setOvText(String(ov));
    run("set chunk config", () => api.setChunkConfig({ max_tokens: m, overlap: ov }), refreshHealth);
  }
  function commitOverlap(v: number) {
    const ov = Math.max(0, Math.min(maxTokens - 1, Math.round(v)));
    setOverlap(ov);
    setOvText(String(ov));
    run("set chunk config", () => api.setChunkConfig({ max_tokens: maxTokens, overlap: ov }), refreshHealth);
  }

  // ── live preview ─────────────────────────────────────────────────────────
  const [text, setText] = useState("");
  const [preview, setPreview] = useState<ChunkPreviewResp | null>(null);
  const [previewing, setPreviewing] = useState(false);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Re-preview on text or knob change, debounced (no embed cost, but no need to
  // spam the endpoint per keystroke). Empty text clears the preview.
  useEffect(() => {
    if (debounceRef.current) clearTimeout(debounceRef.current);
    if (!text.trim()) {
      setPreview(null);
      return;
    }
    debounceRef.current = setTimeout(async () => {
      setPreviewing(true);
      try {
        // Use the current (possibly uncommitted) knob values so the preview tracks
        // the steppers live, even before a commit lands in /health.
        setPreview(await api.chunkPreview({ text, max_tokens: maxTokens, overlap }));
      } catch (e) {
        toast("error", `preview: ${(e as Error).message}`);
      } finally {
        setPreviewing(false);
      }
    }, 350);
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current);
    };
  }, [text, maxTokens, overlap]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <Card className="space-y-3">
      <div className="flex items-center gap-2">
        <Scissors size={16} className="text-accent" />
        <h3 className="text-sm font-semibold">Ingest chunking</h3>
        <div className="flex-1" />
        <span className="text-xs text-fg-muted">
          cap <code className="rounded bg-surface-2 px-1">{maxTokens}</code> tok · overlap{" "}
          <code className="rounded bg-surface-2 px-1">{overlap}</code>
        </span>
      </div>
      <p className="text-xs text-fg-muted">
        How prose is cut into chunks at store time, before embedding. Cuts on natural
        boundaries first; only window-splits a unit that alone exceeds the cap (overlap
        carries context across those forced cuts). An atomic entry under the cap stays
        one chunk. Tokens are an approximate count — leave headroom under your embed
        server&apos;s context limit. Live, no restart.
      </p>

      <div className="flex flex-wrap items-end gap-4">
        <ChunkStepper
          label="Max tokens / chunk"
          value={maxTokens}
          text={maxText}
          setText={setMaxText}
          min={CHUNK_MAX_FLOOR}
          max={CHUNK_MAX_CEIL}
          step={50}
          onCommit={commitMax}
        />
        <ChunkStepper
          label="Overlap (forced cuts)"
          value={overlap}
          text={ovText}
          setText={setOvText}
          min={0}
          max={maxTokens - 1}
          step={5}
          onCommit={commitOverlap}
        />
      </div>

      {/* live preview */}
      <div className="space-y-2 rounded-lg border bg-bg/40 p-2.5">
        <div className="flex items-center gap-2">
          <Scissors size={14} className="text-fg-muted" />
          <span className="text-xs font-medium text-fg-muted">
            Preview a split — paste prose, see the chunks
          </span>
          <div className="flex-1" />
          {previewing && <span className="text-xs text-fg-muted">…</span>}
        </div>
        <Textarea
          placeholder="paste a memory / document to see how it would chunk at the current settings…"
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={4}
          className="font-mono text-xs"
        />
        {preview && (
          <div className="space-y-1.5">
            <p className="text-xs text-fg-muted">
              {preview.total_tokens} tokens →{" "}
              <span className={preview.count <= 1 ? "text-ok" : "text-accent"}>
                {preview.note}
              </span>
            </p>
            {preview.chunks.map((c) => (
              <div
                key={c.index}
                className="rounded bg-surface-2 px-2 py-1.5 text-xs"
              >
                <div className="mb-1 flex items-center gap-2">
                  <Badge tone="neutral" className="font-mono">
                    #{c.index + 1}
                  </Badge>
                  <span
                    className={
                      "font-mono " +
                      (c.tokens > maxTokens ? "text-danger" : "text-fg-muted")
                    }
                  >
                    {c.tokens} tok
                  </span>
                </div>
                <p className="whitespace-pre-wrap break-words text-fg-muted">
                  {c.text.length > 280 ? c.text.slice(0, 280) + "…" : c.text}
                </p>
              </div>
            ))}
          </div>
        )}
      </div>
    </Card>
  );
}

/** A compact integer stepper (−/field/+) for the chunking knobs. */
function ChunkStepper({
  label,
  value,
  text,
  setText,
  min,
  max,
  step,
  onCommit,
}: {
  label: string;
  value: number;
  text: string;
  setText: (s: string) => void;
  min: number;
  max: number;
  step: number;
  onCommit: (v: number) => void;
}) {
  function commitText() {
    const parsed = parseInt(text, 10);
    if (Number.isNaN(parsed)) {
      setText(String(value));
      return;
    }
    onCommit(parsed);
  }
  return (
    <label className="block">
      <span className="mb-1 block text-xs font-medium text-fg-muted">{label}</span>
      <div className="flex items-center gap-2">
        <Button
          variant="outline"
          className="h-9 w-9 px-0"
          onClick={() => onCommit(value - step)}
          disabled={value <= min}
          title={`−${step}`}
        >
          <Minus size={15} />
        </Button>
        <Input
          type="number"
          min={min}
          max={max}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onBlur={commitText}
          onKeyDown={(e) => {
            if (e.key === "Enter") commitText();
          }}
          className="w-24 text-center font-mono"
        />
        <Button
          variant="outline"
          className="h-9 w-9 px-0"
          onClick={() => onCommit(value + step)}
          disabled={value >= max}
          title={`+${step}`}
        >
          <Plus size={15} />
        </Button>
      </div>
    </label>
  );
}

/** The live re-embed progress bar. Renders done/total + current scope while
 *  running; a success/error summary when finished (dismissible). */
function ReembedProgress({
  progress,
  onDismiss,
}: {
  progress: EmbedProgressResp;
  onDismiss: () => void;
}) {
  const { status, done, total, scope, note, target_model } = progress;
  const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
  const running = status === "running";
  const error = status === "error";

  return (
    <div
      className={
        "space-y-2 rounded-lg border p-3 text-sm " +
        (error
          ? "border-danger/40 bg-danger/5"
          : running
            ? "border-accent/40 bg-accent/5"
            : "border-ok/40 bg-ok/5")
      }
    >
      <div className="flex items-center gap-2">
        {running ? (
          <Loader2 size={15} className="shrink-0 animate-spin text-accent" />
        ) : error ? (
          <XCircle size={15} className="shrink-0 text-danger" />
        ) : (
          <CheckCircle2 size={15} className="shrink-0 text-ok" />
        )}
        <span
          className={
            "font-medium " +
            (error ? "text-danger" : running ? "text-accent" : "text-ok")
          }
        >
          {running
            ? `Re-embedding onto ${target_model || "the new model"}…`
            : error
              ? "Re-embed failed"
              : "Re-embed complete"}
        </span>
        <div className="flex-1" />
        {running ? (
          <span className="font-mono text-xs text-fg-muted">
            {done}/{total}
          </span>
        ) : (
          <button
            onClick={onDismiss}
            className="text-xs text-fg-muted hover:text-fg"
            title="Dismiss"
          >
            dismiss
          </button>
        )}
      </div>

      {/* the bar — only meaningful while running (or as a full bar on done) */}
      {(running || status === "done") && (
        <div className="h-2 overflow-hidden rounded-full bg-surface-2">
          <div
            className={
              "h-full rounded-full transition-all duration-300 " +
              (status === "done" ? "bg-ok" : "bg-accent")
            }
            style={{ width: `${status === "done" ? 100 : pct}%` }}
          />
        </div>
      )}

      {running && scope && (
        <p className="text-xs text-fg-muted">
          current scope: <code className="rounded bg-surface-2 px-1">{scope}</code>
        </p>
      )}
      {!running && note && <p className="break-words text-xs text-fg-muted">{note}</p>}
    </div>
  );
}

function Field({
  label,
  className,
  children,
}: {
  label: string;
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <label className={"block " + (className ?? "")}>
      <span className="mb-1 block text-xs font-medium text-fg-muted">{label}</span>
      {children}
    </label>
  );
}
