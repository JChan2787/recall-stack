"use client";
/**
 * RerankCard — the Connection-tab control for the optional reranker pass.
 *
 * The reranker is a SECOND, finer keep-or-drop gate AFTER the vector threshold: it
 * scores each surviving memory 0–1 (steady-absolute P(yes), read jointly with the
 * message) and drops the ones below a keep-line. It's a SEPARATE hand-launched server
 * (default 5562); recall-stack is a pure HTTP client that degrades to unreranked when
 * it's down. This card is the write-through contract made visible: every control here writes
 * THROUGH to config.toml (survives restart) AND hydrates FROM /health on load (so a
 * power-user's hand-edit is respected).
 *
 * Controls:
 *   - Toggle      → /rerank-toggle: pure-software on/off ("call the reranker or don't").
 *                   Never spawns/kills the server (the operator owns that metal). ON while
 *                   the server is down is VALID — recall degrades, the card warns.
 *   - Endpoint    → /rerank/config: re-point at a different rerank server + set the
 *                   judging instruction. NO re-embed (the text handoff is free) — just a
 *                   client rebuild + persist. Probed for reachability, never blocks.
 *   - Threshold   → /rerank-threshold: the linear 0–1 pickiness dial. Drop score <
 *                   slider. Default LOW (the scores are bimodal; any line in the gap
 *                   works). Tune by EYE in the score-board below.
 *   - Score-board → /rerank/test: type a message, see EVERY candidate + its score,
 *                   sorted, each tagged pass/cut at the live keep-line. The tuning tool.
 */
import { useEffect, useState } from "react";
import {
  Layers, FlaskConical, CheckCircle2, XCircle, AlertTriangle, Save, Loader2,
} from "lucide-react";
import { useStore } from "@/lib/store";
import { api } from "@/lib/api";
import type { RerankPingResp } from "@/lib/schemas";
import { Badge, Button, Card, Input, Switch, Textarea } from "./ui";

export function RerankCard() {
  const health = useStore((s) => s.health);
  const refreshHealth = useStore((s) => s.refreshHealth);
  const run = useStore((s) => s.run);
  const toast = useStore((s) => s.toast);

  const rr = health?.rerank;
  const enabled = rr?.enabled ?? false;
  const reachable = rr?.reachable ?? false;
  const liveUrl = rr?.base_url ?? "";
  const liveModel = rr?.model ?? "default";

  // ── endpoint fields — seeded from /health ──────────────────────────────────
  const [baseUrl, setBaseUrl] = useState("");
  const [model, setModel] = useState("");
  const [instruct, setInstruct] = useState("");
  const [applying, setApplying] = useState(false);

  // ── test-before-apply: ping the TYPED url's readiness without committing ─────
  const [testing, setTesting] = useState(false);
  const [pingResult, setPingResult] = useState<RerankPingResp | null>(null);

  useEffect(() => {
    if (!rr) return;
    setBaseUrl(rr.base_url || "");
    setModel(rr.model || "default");
    // instruct isn't echoed verbatim by /health (only instruct_set), so we leave the
    // field as the user left it; a blank field on first load means "use server default".
  }, [rr?.base_url, rr?.model]); // eslint-disable-line react-hooks/exhaustive-deps

  async function testConnection() {
    if (!urlValid) return;
    setTesting(true);
    setPingResult(null);
    try {
      setPingResult(await api.rerankPing({ base_url: baseUrl.trim() }));
    } catch (e) {
      toast("error", `test connection: ${(e as Error).message}`);
    } finally {
      setTesting(false);
    }
  }

  const urlValid = /^https?:\/\//.test(baseUrl.trim());
  const endpointChanged = baseUrl.trim() !== liveUrl || model.trim() !== liveModel;

  async function applyEndpoint() {
    if (!urlValid) return;
    setApplying(true);
    try {
      const r = await api.rerankConfig({
        base_url: baseUrl.trim(),
        model: model.trim() || "default",
        instruct,
      });
      toast(r.ok ? "ok" : "error", r.note || (r.ok ? "repointed" : "failed"));
      if (r.ok) await refreshHealth();
    } catch (e) {
      toast("error", `apply: ${(e as Error).message}`);
    } finally {
      setApplying(false);
    }
  }

  // NOTE: the keep-line threshold slider + the score-board Probe moved to the
  // CONTROLS tab (RerankThresholdCard in ControlsView, just under Relevance
  // threshold) — they're TUNING dials, siblings of the relevance threshold, not
  // plumbing. This card keeps the WIRING: toggle, endpoint, health, test-connection.

  return (
    <Card className="space-y-4">
      <div className="flex items-center gap-2">
        <Layers size={16} className="text-accent" />
        <h3 className="text-sm font-semibold">Reranker (optional)</h3>
        {enabled ? <Badge tone="ok">on</Badge> : <Badge tone="neutral">off</Badge>}
        <div className="flex-1" />
        {/* live reachability — the second of the two signals */}
        <Badge tone={reachable ? "ok" : "warn"} title={rr?.detail || ""}>
          {reachable ? "server: ready" : "server: down"}
        </Badge>
        <Switch
          checked={enabled}
          onCheckedChange={(v) =>
            run("rerank toggle", () => api.rerankToggle({ enabled: v }), refreshHealth)
          }
        />
      </div>

      <p className="text-xs text-fg-muted">
        A second, finer gate <em>after</em> the relevance threshold: it reads each
        surviving memory together with your message and drops the ones that don&apos;t
        actually fit — cutting the false-neighbours the vector gate lets through. It&apos;s
        a separate server you launch yourself (default{" "}
        <code className="rounded bg-surface-2 px-1">:5562</code>); if it&apos;s down,
        recall just ships unreranked (your turn always survives). Live, no restart.
      </p>

      {/* the enabled-but-unreachable warning (the gap between intent and reality) */}
      {rr?.warning && (
        <div className="flex items-start gap-2 rounded-lg border border-warn/40 bg-warn/5 p-2.5 text-sm">
          <AlertTriangle size={16} className="mt-0.5 shrink-0 text-warn" />
          <p className="text-warn">{rr.warning}</p>
        </div>
      )}

      {/* endpoint re-point */}
      <div className="space-y-3">
        <Field label="Rerank server address">
          <Input
            value={baseUrl}
            onChange={(e) => setBaseUrl(e.target.value)}
            placeholder="http://127.0.0.1:5562"
            spellCheck={false}
            className="font-mono"
          />
        </Field>
        <div className="flex gap-3">
          <Field label="Model (server ignores it; for format-compat)" className="flex-1">
            <Input
              value={model}
              onChange={(e) => setModel(e.target.value)}
              placeholder="default"
              spellCheck={false}
              className="font-mono"
            />
          </Field>
        </div>
        <Field label="Instruction (custom judging prompt; blank = server default)">
          <Textarea
            value={instruct}
            onChange={(e) => setInstruct(e.target.value)}
            placeholder="e.g. Given the assistant's conversation with the user, judge whether this memory is relevant to the current message."
            rows={2}
            className="font-mono text-xs"
          />
        </Field>
        <p className="text-xs text-fg-muted">
          Currently{" "}
          <code className="rounded bg-surface-2 px-1">{liveModel || "?"}</code> @{" "}
          <code className="rounded bg-surface-2 px-1">{liveUrl || "?"}</code>
          {rr?.instruct_set ? " · custom instruction set" : " · default instruction"}.
        </p>
        <div className="flex items-center gap-2">
          <Button variant="outline" onClick={testConnection} disabled={!urlValid || testing}>
            {testing ? <Loader2 size={14} className="animate-spin" /> : <FlaskConical size={14} />}
            {testing ? "Testing…" : "Test Connection"}
          </Button>
          <Button
            variant="primary"
            onClick={applyEndpoint}
            disabled={!urlValid || applying || !endpointChanged}
            title={!endpointChanged ? "Nothing changed from the live endpoint" : undefined}
          >
            {applying ? <Loader2 size={14} className="animate-spin" /> : <Save size={14} />}
            {applying ? "Applying…" : "Apply endpoint"}
          </Button>
          {!reachable && urlValid && !pingResult && (
            <span className="flex items-center gap-1 text-xs text-warn">
              <AlertTriangle size={13} /> server not answering — launch it on that port
            </span>
          )}
        </div>

        {/* test-connection result — verbatim readiness detail for the TYPED url, the
            on-demand rung between the passive badge and the score-board */}
        {pingResult && (
          <div
            className={
              "flex items-start gap-2 rounded-lg border p-2.5 text-sm " +
              (pingResult.ok ? "border-ok/40 bg-ok/5" : "border-danger/40 bg-danger/5")
            }
          >
            {pingResult.ok ? (
              <CheckCircle2 size={16} className="mt-0.5 shrink-0 text-ok" />
            ) : (
              <XCircle size={16} className="mt-0.5 shrink-0 text-danger" />
            )}
            <div className="min-w-0">
              <p className={pingResult.ok ? "font-medium text-ok" : "font-medium text-danger"}>
                {pingResult.ok ? "ready" : "not reachable"}
              </p>
              <p className="break-words text-fg-muted">{pingResult.detail}</p>
            </div>
          </div>
        )}
      </div>
    </Card>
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
