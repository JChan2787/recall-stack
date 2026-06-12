"use client";
/**
 * Controls view — runtime sweep toggle + salience inspection/override.
 *
 * Sweep toggle: drives POST /sweep-toggle (the boot-frozen-flag prereq is done
 * service-side — it's a live wall switch now). Reflected in /health.
 *
 * Salience: GET /salience returns only entries that have DECAYED below 1.0 (the
 * tracker is sparse — anything absent is implicitly fully available at 1.0). So
 * this list IS the live suppression state — Guard 4's visibility guarantee made
 * literal. The slider drives POST /salience/set; dragging one to 1.0 is the Trap-4
 * escape (force a dice-suppressed memory fully available again). In-memory; resets
 * at SessionStart.
 */
import { useEffect, useRef, useState } from "react";
import { Search, Activity, RotateCcw, SlidersHorizontal, FlaskConical, Layers, Minus, Plus, ShieldAlert, Timer, CheckCircle2, XCircle } from "lucide-react";
import { useStore } from "@/lib/store";
import { api } from "@/lib/api";
import type { ProbeData, RerankTestResp } from "@/lib/schemas";
import { Badge, Button, Card, Input, Slider, Switch } from "./ui";

export function ControlsView() {
  const health = useStore((s) => s.health);
  const salience = useStore((s) => s.salience);
  const refreshHealth = useStore((s) => s.refreshHealth);
  const refreshSalience = useStore((s) => s.refreshSalience);
  const run = useStore((s) => s.run);

  // The vector-probe's last result, lifted here so the rerank score-board below can
  // consume its PASS-hits: production gates by the vector threshold
  // FIRST, then reranks only the survivors — so the score-board must rerank the SAME
  // survivors, not a raw unfiltered pull. null until the Threshold probe has run.
  const [vectorProbe, setVectorProbe] = useState<ProbeData | null>(null);

  // The salience gauge must never go silently stale — a stale
  // "Nothing resting — every entry is at full salience" shown while an entry was
  // actually recovering from 0 once misdirected a live diagnosis. Refresh on every mount (the
  // old `if (!salience)` guard kept the first fetch forever) AND whenever the
  // window regains focus/visibility — the evaluation loop is exactly "type test
  // messages elsewhere, alt-tab back to read the gauge".
  useEffect(() => {
    refreshSalience();
    const onVisible = () => {
      if (document.visibilityState === "visible") refreshSalience();
    };
    window.addEventListener("focus", onVisible);
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      window.removeEventListener("focus", onVisible);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [refreshSalience]);

  return (
    <div className="space-y-5">
      {/* recall breadth — how many memories per scope */}
      <TopKCard />

      {/* oversized-input recall guard */}
      <MaxInputTokensCard />

      {/* relevance threshold — the calibration control. Its probe result is
          lifted up so the rerank score-board can rerank its survivors. */}
      <ThresholdCard onProbeResult={setVectorProbe} />

      {/* rerank keep-line — the SECOND tuning dial, sibling of the
          relevance threshold. The reranker's WIRING (toggle/endpoint/health) lives
          on the Connection tab; the keep-line + score-board are tuning, so they live
          here. Renders only when the reranker is reachable/configured. The score-board
          reranks the vector-probe's PASS-hits — so it must see them. */}
      <RerankThresholdCard vectorProbe={vectorProbe} />

      {/* sweep toggle */}
      <Card className="space-y-2">
        <div className="flex items-center gap-2">
          <Search size={16} className="text-accent" />
          <h3 className="text-sm font-semibold">Lexical sweep</h3>
          <div className="flex-1" />
          <Switch
            checked={health?.lexical_sweep ?? false}
            onCheckedChange={(v) =>
              run("sweep toggle", () => api.sweepToggle({ enabled: v }), refreshHealth)
            }
          />
        </div>
        <p className="text-xs text-fg-muted">
          The secondary path: scans your raw message for Codex keywords (reaches
          anchor-less entries). Default off — your prose drifts, so clean-token
          matches are the exception. Flip on when deliberately hunting. Live —
          no restart.
        </p>
      </Card>

      {/* conditional gate */}
      <GateCard />

      {/* salience */}
      <Card className="space-y-3">
        <div className="flex items-center gap-2">
          <Activity size={16} className="text-accent" />
          <h3 className="text-sm font-semibold">Salience</h3>
          {health?.salience.enabled ? (
            <Badge tone="ok">on</Badge>
          ) : (
            <Badge tone="warn">off</Badge>
          )}
          <div className="flex-1" />
          {health?.salience && (
            <span className="text-xs text-fg-muted">
              floor {health.salience.floor} · decay {health.salience.decay} · recovery {health.salience.recovery}
            </span>
          )}
        </div>
        <p className="text-xs text-fg-muted">
          Each entry carries a salience{" "}
          <code className="rounded bg-surface-2 px-1">s ∈ [0,1]</code>; a matched
          memory ships only if it clears a Bernoulli gate, then habituates down and
          recovers per message. The list below is everything currently{" "}
          <em>resting</em> below 1.0 — the live suppression state. Drag a slider to
          1.0 to force it fully available again.
        </p>

        {!salience?.enabled && (
          <p className="text-sm text-fg-muted">Salience is disabled — nothing to tune.</p>
        )}

        {salience?.enabled && Object.keys(salience.tracked).length === 0 && (
          <p className="text-sm text-fg-muted">
            Nothing resting — every entry is at full salience (1.0).
          </p>
        )}

        <div className="space-y-3">
          {salience?.enabled &&
            Object.entries(salience.tracked)
              .sort((a, b) => a[1] - b[1]) // most-suppressed first
              .map(([id, s]) => (
                <SalienceRow key={id} id={id} value={s} onChanged={refreshSalience} />
              ))}
        </div>
      </Card>
    </div>
  );
}

function SalienceRow({
  id,
  value,
  onChanged,
}: {
  id: string;
  value: number;
  onChanged: () => Promise<void>;
}) {
  const run = useStore((s) => s.run);
  const [local, setLocal] = useState(value);

  // keep in sync if the server value changes under us (refresh)
  useEffect(() => setLocal(value), [value]);

  const tone = local < 0.25 ? "danger" : local < 0.6 ? "warn" : "ok";

  return (
    <div className="space-y-1.5">
      <div className="flex items-center gap-2">
        <code className="truncate text-xs text-accent" title={id}>{id}</code>
        <div className="flex-1" />
        <Badge tone={tone}>{local.toFixed(2)}</Badge>
        <Button
          variant="ghost"
          className="px-1.5 py-1 text-xs"
          title="Force fully available (1.0) — the Trap-4 escape"
          onClick={() =>
            run(
              "salience → 1.0",
              () => api.salienceSet({ id, salience: 1.0 }),
              onChanged,
            )
          }
        >
          <RotateCcw size={13} /> reset
        </Button>
      </div>
      <Slider
        value={local}
        onValueChange={setLocal}
        onCommit={(v) =>
          run("set salience", () => api.salienceSet({ id, salience: v }), onChanged)
        }
      />
    </div>
  );
}

/**
 * Recall breadth — top_k. How many memories recall retrieves PER SCOPE. An
 * integer stepper (1–20, the backend's clamp ceiling). Live wall-switch via POST
 * /top-k, reflected in /health — same boot-frozen-flag-freed pattern as the threshold.
 * Stepper (not the 0–1 Slider primitive) because it's a discrete count, not a ratio.
 */
const TOP_K_MIN = 1;
const TOP_K_MAX = 20;

function TopKCard() {
  const health = useStore((s) => s.health);
  const refreshHealth = useStore((s) => s.refreshHealth);
  const run = useStore((s) => s.run);

  const serverTopK = health?.top_k ?? 5;
  const [local, setLocal] = useState(serverTopK);
  const [text, setText] = useState(String(serverTopK));

  // Re-sync when the server value changes under us (refresh / another client).
  useEffect(() => {
    setLocal(serverTopK);
    setText(String(serverTopK));
  }, [serverTopK]);

  function commit(v: number) {
    const clamped = Math.max(TOP_K_MIN, Math.min(TOP_K_MAX, Math.round(v)));
    setLocal(clamped);
    setText(String(clamped));
    run("set top_k", () => api.setTopK({ top_k: clamped }), refreshHealth);
  }

  function commitText() {
    const parsed = parseInt(text, 10);
    if (Number.isNaN(parsed)) {
      setText(String(local));
      return;
    }
    commit(parsed);
  }

  return (
    <Card className="space-y-3">
      <div className="flex items-center gap-2">
        <Layers size={16} className="text-accent" />
        <h3 className="text-sm font-semibold">Recall breadth (top-K)</h3>
        <div className="flex-1" />
        <span className="text-xs text-fg-muted">
          up to <code className="rounded bg-surface-2 px-1">{local}</code> per scope
        </span>
      </div>
      <p className="text-xs text-fg-muted">
        How many nearest memories recall pulls from each scope before the threshold
        filters them. Higher casts a wider net (more candidates, more noise risk);
        lower keeps it tight. Range {TOP_K_MIN}–{TOP_K_MAX}. Live, no restart.
      </p>

      <div className="flex items-center gap-2">
        <Button
          variant="outline"
          className="h-9 w-9 px-0"
          onClick={() => commit(local - 1)}
          disabled={local <= TOP_K_MIN}
          title="−1"
        >
          <Minus size={15} />
        </Button>
        <Input
          type="number"
          min={TOP_K_MIN}
          max={TOP_K_MAX}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onBlur={commitText}
          onKeyDown={(e) => {
            if (e.key === "Enter") commitText();
          }}
          className="w-20 text-center font-mono"
        />
        <Button
          variant="outline"
          className="h-9 w-9 px-0"
          onClick={() => commit(local + 1)}
          disabled={local >= TOP_K_MAX}
          title="+1"
        >
          <Plus size={15} />
        </Button>
      </div>
    </Card>
  );
}

/**
 * Conditional gate — master switch + global default window (turns). The
 * toggle is a live write-through (POST /gate-toggle persists to config.toml); the
 * window stepper is the GLOBAL default a gated memory inherits when its own Gate
 * drawer leaves the window blank. Per-memory gates are set on each memory's card.
 */
const GATE_WINDOW_MIN = 1;
const GATE_WINDOW_MAX = 50;

function GateCard() {
  const health = useStore((s) => s.health);
  const refreshHealth = useStore((s) => s.refreshHealth);
  const run = useStore((s) => s.run);

  const enabled = health?.gate?.enabled ?? false;
  const serverWindow = health?.gate?.default_window ?? 5;
  const openHolds = health?.gate?.open_holds ?? 0;
  const [text, setText] = useState(String(serverWindow));
  useEffect(() => {
    setText(String(serverWindow));
  }, [serverWindow]);

  function commitWindow() {
    const parsed = parseInt(text, 10);
    if (Number.isNaN(parsed)) {
      setText(String(serverWindow));
      return;
    }
    const clamped = Math.max(GATE_WINDOW_MIN, Math.min(GATE_WINDOW_MAX, parsed));
    setText(String(clamped));
    run("set gate window", () => api.setGateWindow({ gate_window: clamped }), refreshHealth);
  }

  return (
    <Card className="space-y-3">
      <div className="flex items-center gap-2">
        <Timer size={16} className="text-accent" />
        <h3 className="text-sm font-semibold">Conditional gate</h3>
        {enabled ? <Badge tone="ok">on</Badge> : <Badge tone="warn">off</Badge>}
        <div className="flex-1" />
        {enabled && openHolds > 0 && (
          <span className="text-xs text-fg-muted">{openHolds} window(s) open</span>
        )}
        <Switch
          checked={enabled}
          onCheckedChange={(v) =>
            run("gate toggle", () => api.gateToggle({ enabled: v }), refreshHealth)
          }
        />
      </div>
      <p className="text-xs text-fg-muted">
        A memory with a gate (set on its card) ships only inside the turn-window
        another memory opens by firing — outside it, it&apos;s suppressed regardless
        of relevance. A pure filter: it never summons a memory, only vetoes one. The
        gate-memory is held quiet for the window&apos;s life so it can&apos;t keep
        re-opening it. Default off — opt-in, harmless until you gate a memory. Live,
        no restart, persisted.
      </p>

      {enabled && (
        <div className="flex items-center gap-2">
          <span className="text-xs text-fg-muted">global default window</span>
          <Input
            type="number"
            min={GATE_WINDOW_MIN}
            max={GATE_WINDOW_MAX}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onBlur={commitWindow}
            onKeyDown={(e) => {
              if (e.key === "Enter") commitWindow();
            }}
            className="w-20 text-center font-mono"
          />
          <span className="text-xs text-fg-muted">turns (per-memory override wins)</span>
        </div>
      )}
    </Card>
  );
}

/**
 * Oversized-input recall guard — max_input_tokens. When a raw
 * prompt exceeds this token count (tiktoken), /recall SKIPS retrieval entirely (no
 * embed, no sweep) and injects an honest "skipped, input too large" marker instead
 * of a silently-empty block. An integer stepper (256–32000), live wall-switch via
 * POST /max-input-tokens, reflected in /health — same boot-frozen-flag-freed pattern
 * as Top-K. Stepper (not the 0–1 Slider) because it's a discrete token count. Wide
 * step buttons (±250) because the meaningful range is in the thousands.
 */
const MAX_INPUT_MIN = 256;
const MAX_INPUT_MAX = 32000;
const MAX_INPUT_STEP = 250;

function MaxInputTokensCard() {
  const health = useStore((s) => s.health);
  const refreshHealth = useStore((s) => s.refreshHealth);
  const run = useStore((s) => s.run);

  const serverValue = health?.max_input_tokens ?? 3000;
  const [local, setLocal] = useState(serverValue);
  const [text, setText] = useState(String(serverValue));

  // Re-sync when the server value changes under us (refresh / another client).
  useEffect(() => {
    setLocal(serverValue);
    setText(String(serverValue));
  }, [serverValue]);

  function commit(v: number) {
    const clamped = Math.max(MAX_INPUT_MIN, Math.min(MAX_INPUT_MAX, Math.round(v)));
    setLocal(clamped);
    setText(String(clamped));
    run("set max input tokens", () => api.setMaxInputTokens({ max_input_tokens: clamped }), refreshHealth);
  }

  function commitText() {
    const parsed = parseInt(text, 10);
    if (Number.isNaN(parsed)) {
      setText(String(local));
      return;
    }
    commit(parsed);
  }

  return (
    <Card className="space-y-3">
      <div className="flex items-center gap-2">
        <ShieldAlert size={16} className="text-accent" />
        <h3 className="text-sm font-semibold">Oversized-input guard</h3>
        <div className="flex-1" />
        <span className="text-xs text-fg-muted">
          skip recall over <code className="rounded bg-surface-2 px-1">{local}</code> tokens
        </span>
      </div>
      <p className="text-xs text-fg-muted">
        When your message is bigger than this (a huge paste — CSV, code wall, long
        doc), recall is skipped entirely: no embed, no keyword sweep, and an honest
        &ldquo;skipped, too large&rdquo; marker instead of a mysteriously-empty
        block. Embedding a giant paste truncates and dilutes the query, so recall
        whiffs exactly when it&rsquo;s needed. Range {MAX_INPUT_MIN}&ndash;{MAX_INPUT_MAX}
        {" "}(high = effectively off). Live, no restart.
      </p>

      <div className="flex items-center gap-2">
        <Button
          variant="outline"
          className="h-9 w-9 px-0"
          onClick={() => commit(local - MAX_INPUT_STEP)}
          disabled={local <= MAX_INPUT_MIN}
          title={`−${MAX_INPUT_STEP}`}
        >
          <Minus size={15} />
        </Button>
        <Input
          type="number"
          min={MAX_INPUT_MIN}
          max={MAX_INPUT_MAX}
          step={MAX_INPUT_STEP}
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
          onClick={() => commit(local + MAX_INPUT_STEP)}
          disabled={local >= MAX_INPUT_MAX}
          title={`+${MAX_INPUT_STEP}`}
        >
          <Plus size={15} />
        </Button>
      </div>
    </Card>
  );
}

/**
 * Relevance threshold calibration. Slider (0–1, step 0.01) + an editable
 * number field, two-way bound. The cutoff DISTANCE the threshold maps to is shown
 * (threshold is a friendly inversion of cosine distance: ship iff distance ≤
 * 1−threshold). The test-query box (ProbeBox) below it shows REAL per-hit distances
 * and which pass/cut at the current setting — calibrate by seeing the numbers.
 *
 * Also hosts the per-memory floor MASTER mode switch (Global vs
 * Per-Memory thresholds — placed beside the
 * global slider it modifies). ON → a memory carrying its own floor (set in the
 * memory card's Floor drawer) is judged against max(global, floor); OFF → global
 * only, floors dormant (values survive the flip). Write-through via /floor-toggle.
 */
function ThresholdCard({ onProbeResult }: { onProbeResult: (r: ProbeData | null) => void }) {
  const health = useStore((s) => s.health);
  const refreshHealth = useStore((s) => s.refreshHealth);
  const run = useStore((s) => s.run);

  const serverThreshold = health?.relevance_threshold ?? 0.3;
  const floorOn = health?.relevance_floor_enabled ?? false;
  const [local, setLocal] = useState(serverThreshold);
  const [text, setText] = useState(serverThreshold.toFixed(2));

  // Re-sync when the server value changes under us (refresh / another client).
  useEffect(() => {
    setLocal(serverThreshold);
    setText(serverThreshold.toFixed(2));
  }, [serverThreshold]);

  const cutoff = (1 - local).toFixed(2);

  function commit(v: number) {
    const clamped = Math.max(0, Math.min(1, v));
    setLocal(clamped);
    setText(clamped.toFixed(2));
    run("set threshold", () => api.setThreshold({ threshold: clamped }), refreshHealth);
  }

  // Number-field commit: parse on blur / Enter; ignore garbage (revert to local).
  function commitText() {
    const parsed = parseFloat(text);
    if (Number.isNaN(parsed)) {
      setText(local.toFixed(2));
      return;
    }
    commit(parsed);
  }

  return (
    <Card className="space-y-3">
      <div className="flex items-center gap-2">
        <SlidersHorizontal size={16} className="text-accent" />
        <h3 className="text-sm font-semibold">Relevance threshold</h3>
        <div className="flex-1" />
        <span className="text-xs text-fg-muted">
          ships if cosine distance ≤ <code className="rounded bg-surface-2 px-1">{cutoff}</code>
        </span>
      </div>
      <p className="text-xs text-fg-muted">
        How close a memory must be to your message to inject. 0 = accept everything,
        1 = exact only. Higher = stricter. The default 0.3 lets thin queries surface
        loose near-misses — drag up to tighten. Live, no restart.
      </p>

      <div className="flex items-center gap-3">
        <div className="flex-1">
          <Slider value={local} onValueChange={setLocal} onCommit={commit} />
        </div>
        <Input
          type="number"
          min={0}
          max={1}
          step={0.01}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onBlur={commitText}
          onKeyDown={(e) => {
            if (e.key === "Enter") commitText();
          }}
          className="w-20 text-center font-mono"
        />
      </div>

      {/* The Global vs Per-Memory mode switch (the ONE switch; per-memory
          floors are values, not toggles). Flipping never erases floor values. */}
      <div className="flex items-center gap-2 rounded-lg border bg-bg/40 px-2.5 py-2">
        <span className="text-xs font-medium">Per-memory floors</span>
        {floorOn ? <Badge tone="ok">on</Badge> : <Badge tone="neutral">off</Badge>}
        <span className="flex-1 text-xs text-fg-muted">
          A memory carrying its own floor (set on its card) is held to{" "}
          <code className="rounded bg-surface-2 px-1">max(global, floor)</code> —
          stricter only. Off = everyone obeys the global bar; floor values are kept,
          just dormant. Live, no restart, persisted.
        </span>
        <Switch
          checked={floorOn}
          onCheckedChange={(v) =>
            run("floor mode", () => api.floorToggle({ enabled: v }), refreshHealth)
          }
        />
      </div>

      <ProbeBox onResult={onProbeResult} />
    </Card>
  );
}

/**
 * Test-query box — POST /probe shows the top hits' RAW cosine distances and which
 * pass/cut at the CURRENT live threshold. The SillyTavern "see the numbers" move:
 * tune the slider above by watching where real hits and near-misses actually fall.
 * Each probe EMBEDS the query (an embed-server round-trip), so it fires on Enter /
 * button — NOT per keystroke (debounce-by-intent: the user signals "probe now").
 *
 * onResult lifts the latest probe result up to ControlsView so the rerank score-board
 * can rerank its PASS-hits. Called on every probe (and cleared to null
 * when the query is emptied) so the rerank probe's gate tracks the live vector result.
 */
function ProbeBox({ onResult }: { onResult: (r: ProbeData | null) => void }) {
  const [query, setQuery] = useState("");
  const [result, setResult] = useState<ProbeData | null>(null);
  const [loading, setLoading] = useState(false);
  const toast = useStore((s) => s.toast);
  // re-probe automatically when the threshold changes, IF a query was already run
  const threshold = useStore((s) => s.health?.relevance_threshold);
  // The floor mode changes each hit's effective bar server-side, so a
  // mode flip must re-probe too — same staleness rule as a threshold drag.
  const floorEnabled = useStore((s) => s.health?.relevance_floor_enabled);
  const lastQuery = useRef("");

  async function probe(q: string) {
    if (!q.trim()) {
      setResult(null);
      onResult(null);
      return;
    }
    setLoading(true);
    lastQuery.current = q;
    try {
      const r = await api.probe({ query: q });
      setResult(r);
      onResult(r);
    } catch (e) {
      toast("error", `probe: ${(e as Error).message}`);
    } finally {
      setLoading(false);
    }
  }

  // When the threshold OR the floor mode changes, re-probe the last query so the
  // PASS/cut marks update live as the user drags the slider above (no re-typing).
  useEffect(() => {
    if (lastQuery.current) probe(lastQuery.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [threshold, floorEnabled]);

  return (
    <div className="space-y-2 rounded-lg border bg-bg/40 p-2.5">
      <div className="flex items-center gap-2">
        <FlaskConical size={14} className="text-fg-muted" />
        <span className="text-xs font-medium text-fg-muted">
          Test a query — see the distances
        </span>
      </div>
      <div className="flex gap-2">
        <Input
          placeholder="type a message to probe…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") probe(query);
          }}
        />
        <Button variant="primary" onClick={() => probe(query)} disabled={loading}>
          {loading ? "…" : "Probe"}
        </Button>
      </div>

      {result && (
        <div className="space-y-1">
          <p className="text-xs text-fg-muted">{result.note}</p>
          {/* Name the layers the probe still can't see, so a
              PASS is never read as a production guarantee. */}
          <p className="text-[11px] italic text-fg-muted">
            Models the vector bar, per-memory floors, and gate windows. Salience
            dice and the rerank keep-line still apply in production — a PASS here
            can rest or be cut.
          </p>
          {result.hits.map((h, i) => (
            <div
              key={i}
              className="flex items-center gap-2 rounded bg-surface-2 px-2 py-1 text-xs"
            >
              <Badge tone={h.passes ? "ok" : "neutral"} className="font-mono">
                {h.distance.toFixed(3)}
              </Badge>
              <span className={h.passes ? "text-ok" : "text-fg-muted"}>
                {h.passes ? "PASS" : "cut"}
              </span>
              {/* This hit carries its own floor: show the bar it was
                  actually judged against. Accent when the floor IS the bar (it
                  outranks the global), neutral when dormant (≤ global). */}
              {h.floor != null && (
                <Badge
                  tone={h.floor > result.threshold ? "accent" : "neutral"}
                  className="font-mono"
                  title={
                    h.floor > result.threshold
                      ? `judged against its own floor ${h.floor.toFixed(2)} (cutoff distance ≤ ${(1 - h.floor).toFixed(2)})`
                      : `floor ${h.floor.toFixed(2)} is ≤ the global threshold — inactive (max() picks global)`
                  }
                >
                  floor {h.floor.toFixed(2)}
                </Badge>
              )}
              {/* The gate layer's verdict: a vector PASS behind a
                  closed window would still be vetoed in production — an easy
                  misread. Only the closed state earns a badge; open/ungated is the
                  unremarkable case. */}
              {h.gate_state === "closed" && (
                <Badge
                  tone="warn"
                  title="This memory is gated and its window is closed as of the next turn — production recall would veto it even though it clears the vector bar."
                >
                  gated — closed
                </Badge>
              )}
              <span className="truncate text-fg-muted" title={h.content}>
                {h.content}
              </span>
            </div>
          ))}
          {result.hits.length === 0 && (
            <p className="text-xs text-fg-muted">No memories in scope to probe.</p>
          )}
        </div>
      )}
    </div>
  );
}

/**
 * Rerank keep-line — the SECOND tuning dial, sibling of the relevance
 * threshold above. The reranker's WIRING (toggle, endpoint, health, test-connection)
 * lives on the Connection tab (RerankCard); this is purely the by-eye TUNING surface,
 * so it belongs here in Controls next to the relevance threshold.
 *
 * Hydrates from /health.rerank.threshold, writes through /rerank-threshold. The
 * keep-line is a plain linear 0–1 dial: a survivor scoring below it is cut. Renders
 * only when the rerank SERVER IS REACHABLE (rr.reachable) — the score-board literally
 * can't score without a live server, so the truthful condition for showing the tuning
 * surface is "there's a server up to tune against." This shows whether or not the
 * toggle is ON (the A/B lever: tune by eye while OFF, then flip on); it HIDES when the
 * server is down (e.g. killed to reclaim VRAM) — nothing to tune, no dead dial.
 */
function RerankThresholdCard({ vectorProbe }: { vectorProbe: ProbeData | null }) {
  const health = useStore((s) => s.health);
  const refreshHealth = useStore((s) => s.refreshHealth);
  const run = useStore((s) => s.run);

  const rr = health?.rerank;
  const serverThreshold = rr?.threshold ?? 0.05;
  const [local, setLocal] = useState(serverThreshold);
  const [text, setText] = useState(serverThreshold.toFixed(2));

  useEffect(() => {
    setLocal(serverThreshold);
    setText(serverThreshold.toFixed(2));
  }, [serverThreshold]);

  function commit(v: number) {
    const clamped = Math.max(0, Math.min(1, v));
    setLocal(clamped);
    setText(clamped.toFixed(2));
    run("set rerank threshold", () => api.setRerankThreshold({ threshold: clamped }), refreshHealth);
  }
  function commitText() {
    const parsed = parseFloat(text);
    if (Number.isNaN(parsed)) {
      setText(local.toFixed(2));
      return;
    }
    commit(parsed);
  }

  // Server down (or no rerank block at all) → hide the tuning surface; the score-board
  // can't score against a dead server, so a keep-line dial here would be a dead control.
  // Reachable (regardless of the toggle) → show it, so you can tune before flipping on.
  if (!rr?.reachable) return null;

  return (
    <Card className="space-y-3">
      <div className="flex items-center gap-2">
        <Layers size={16} className="text-accent" />
        <h3 className="text-sm font-semibold">Rerank keep-line</h3>
        {rr.enabled ? <Badge tone="ok">on</Badge> : <Badge tone="neutral">off</Badge>}
        <div className="flex-1" />
        <span className="text-xs text-fg-muted">
          drops score &lt; <code className="rounded bg-surface-2 px-1">{local.toFixed(2)}</code>
        </span>
      </div>
      <p className="text-xs text-fg-muted">
        The reranker&apos;s pickiness dial — a survivor scoring below this is cut. Low
        (≈0.05) drops the obvious topical false-neighbours while keeping genuine
        memories; the cut-line is a taste call on emotional queries, so tune by eye in
        the score-board. Only fires when the reranker is toggled on (Connection tab).
        Live, no restart.
      </p>

      <div className="flex items-center gap-3">
        <div className="flex-1">
          <Slider value={local} onValueChange={setLocal} onCommit={commit} />
        </div>
        <Input
          type="number"
          min={0}
          max={1}
          step={0.01}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onBlur={commitText}
          onKeyDown={(e) => {
            if (e.key === "Enter") commitText();
          }}
          className="w-20 text-center font-mono"
        />
      </div>

      <RerankProbeBox vectorProbe={vectorProbe} />
    </Card>
  );
}

/**
 * The rerank score-board (the Probe) — see EVERY vector-survivor + its
 * rerank score, sorted high→low, each tagged pass/cut at the live keep-line.
 *
 * Chained off the vector Threshold probe instead of pulling its own raw
 * candidates. Production gates by the vector threshold FIRST then reranks the survivors;
 * an earlier score-board reranked the UNFILTERED top-K, so it (a) misrepresented production
 * and (b) sent a bigger batch — an activation spike large enough to freeze the machine.
 *
 * Now: it has NO query input of its own. It consumes `vectorProbe` (the Threshold
 * probe's last result), feeds ONLY the PASS-hits (the vector survivors) to /rerank/test
 * as explicit `documents`, and reuses the same query. It stays GATED — disabled + a
 * "run the Threshold probe first" prompt — until the vector probe has produced ≥1 PASS
 * hit. The forward pass NEVER fires automatically (by design): dragging the
 * vector threshold re-probes the vector side live, but reranking is ALWAYS a manual
 * Score click. We snapshot the survivor set AT click-time so a stale render can't
 * silently rerank a different set than what's shown.
 */
function RerankProbeBox({ vectorProbe }: { vectorProbe: ProbeData | null }) {
  const [result, setResult] = useState<RerankTestResp | null>(null);
  const [loading, setLoading] = useState(false);
  const toast = useStore((s) => s.toast);

  // The vector survivors: PASS-hits only (production reranks the gated set, not the
  // raw pull). Empty until the Threshold probe runs and something clears the gate.
  const passHits = vectorProbe?.hits.filter((h) => h.passes) ?? [];
  const query = vectorProbe?.query ?? "";
  const ready = query.trim().length > 0 && passHits.length > 0;

  async function score() {
    if (!ready) return;
    setLoading(true);
    try {
      // Feed the vector survivors explicitly — the server reranks THESE exact docs
      // against the same query (no second corpus pull), mirroring production.
      setResult(
        await api.rerankTest({
          query,
          documents: passHits.map((h) => h.content),
        }),
      );
    } catch (e) {
      toast("error", `rerank probe: ${(e as Error).message}`);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-2 rounded-lg border bg-bg/40 p-2.5">
      <div className="flex items-center gap-2">
        <FlaskConical size={14} className="text-fg-muted" />
        <span className="text-xs font-medium text-fg-muted">
          Score-board — rerank the Threshold probe&apos;s survivors
        </span>
      </div>
      <div className="flex items-center gap-2">
        <span className="flex-1 text-xs text-fg-muted">
          {ready ? (
            <>
              Reranks the <code className="rounded bg-surface-2 px-1">{passHits.length}</code>{" "}
              memor{passHits.length === 1 ? "y" : "ies"} that PASS the relevance threshold
              for{" "}
              <span className="text-fg">&ldquo;{query.length > 60 ? query.slice(0, 60) + "…" : query}&rdquo;</span>.
            </>
          ) : (
            <>Run the <span className="text-fg">Threshold probe</span> above first — this reranks its passing survivors.</>
          )}
        </span>
        <Button variant="primary" onClick={score} disabled={loading || !ready}>
          {loading ? "…" : "Score"}
        </Button>
      </div>
      {result && (
        <div className="space-y-1.5">
          <p className="text-xs text-fg-muted">{result.note}</p>
          {result.hits.map((h, i) => (
            <div
              key={i}
              className={
                "rounded px-2 py-1.5 text-xs " +
                (h.passes ? "bg-ok/5 border border-ok/30" : "bg-danger/5 border border-danger/20")
              }
            >
              <div className="mb-1 flex items-center gap-2">
                {h.passes ? (
                  <CheckCircle2 size={13} className="shrink-0 text-ok" />
                ) : (
                  <XCircle size={13} className="shrink-0 text-danger" />
                )}
                <span className={"font-mono " + (h.passes ? "text-ok" : "text-danger")}>
                  {h.score.toExponential(2)}
                </span>
                {h.scope && (
                  <Badge tone="neutral" className="font-mono">
                    {h.scope}
                  </Badge>
                )}
                <span className="text-fg-muted">{h.passes ? "keep" : "cut"}</span>
              </div>
              <p className="whitespace-pre-wrap break-words text-fg-muted">
                {h.content.length > 220 ? h.content.slice(0, 220) + "…" : h.content}
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
