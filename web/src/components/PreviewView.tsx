"use client";
/**
 * User-turn preview panel.
 *
 * Shows the assembled USER-TURN payload the way the harness stacks it — the recall
 * block this service produced + the user's typed message (block prepends, message
 * last). The harness does NOT surface how the prompt is
 * constructed (unlike the visible pipeline this was adapted from in SpindL); this
 * is the only window into what the recall service injects.
 *
 * HONEST SCOPE (deliberately locked): the global date/time-hook line is OMITTED.
 * That omission is exactly what makes the preview 100%% service-side truth — both
 * halves are things this service already owns (no transcript parsing, no sibling-
 * hook capture, no reconstruction guesswork). It is NOT the full model context
 * (system prompt / tools / history / model internals are a black box, out of scope).
 * The panel says all of this plainly — no implied claim it's the literal full render.
 */
import { useEffect, useState } from "react";
import { Eye, RefreshCw, Copy, Check, MessageSquare, Layers } from "lucide-react";
import { useStore } from "@/lib/store";
import { Badge, Button, Card } from "./ui";

type Mode = "assembled" | "split";

export function PreviewView() {
  const lastRecall = useStore((s) => s.lastRecall);
  const refreshLastRecall = useStore((s) => s.refreshLastRecall);
  const [mode, setMode] = useState<Mode>("assembled");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    refreshLastRecall();
  }, [refreshLastRecall]);

  const copy = async () => {
    if (!lastRecall) return;
    await navigator.clipboard.writeText(lastRecall.assembled);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="space-y-4">
      <Card className="space-y-2 border-accent/30">
        <div className="flex items-center gap-2">
          <Eye size={16} className="text-accent" />
          <h3 className="text-sm font-semibold">User-turn preview</h3>
          <div className="flex-1" />
          <Button variant="ghost" onClick={refreshLastRecall}>
            <RefreshCw size={14} /> Refresh
          </Button>
        </div>
        <p className="text-xs text-fg-muted">
          The assembled user-turn payload: <strong>recall block + your message</strong>,
          stacked the way the harness stacks them (block first, message last). The
          date/time-hook line is <strong>omitted</strong> (by design). This is{" "}
          <strong>not</strong> the full model context — system prompt, tools, history,
          and the model internals are a black box and out of scope.
        </p>
      </Card>

      {!lastRecall?.has_fired ? (
        <Card>
          <p className="text-sm text-fg-muted">
            No recall has fired yet this session. Type a normal message to your
            assistant, then hit Refresh — the most recent turn shows here.
          </p>
        </Card>
      ) : (
        <>
          <div className="flex items-center gap-2">
            <ModeTab active={mode === "assembled"} onClick={() => setMode("assembled")} icon={Layers} label="Assembled" />
            <ModeTab active={mode === "split"} onClick={() => setMode("split")} icon={MessageSquare} label="Split (block / message)" />
            <div className="flex-1" />
            <Button variant="outline" onClick={copy}>
              {copied ? <Check size={14} className="text-ok" /> : <Copy size={14} />}
              {copied ? "Copied" : "Copy assembled"}
            </Button>
          </div>

          {mode === "assembled" ? (
            <Card>
              <div className="mb-2 flex items-center gap-2">
                <Badge tone="accent">assembled user turn</Badge>
                <span className="text-xs text-fg-muted">{lastRecall.assembled.length} chars</span>
              </div>
              {lastRecall.assembled.trim() === lastRecall.prompt.trim() ? (
                <p className="text-xs text-fg-muted">
                  (No recall block this turn — your message went in clean, nothing injected.)
                </p>
              ) : null}
              <Pre text={lastRecall.assembled} />
            </Card>
          ) : (
            <div className="space-y-3">
              <Card>
                <div className="mb-2 flex items-center gap-2">
                  <Badge tone="accent">recall block (injected, prepended)</Badge>
                  <span className="text-xs text-fg-muted">{lastRecall.block.length} chars</span>
                </div>
                {lastRecall.block.trim() ? (
                  <Pre text={lastRecall.block} />
                ) : (
                  <p className="text-xs text-fg-muted">empty — nothing was injected this turn</p>
                )}
              </Card>
              <Card>
                <div className="mb-2 flex items-center gap-2">
                  <Badge tone="neutral">your typed message (last)</Badge>
                </div>
                <Pre text={lastRecall.prompt} />
              </Card>
            </div>
          )}
        </>
      )}
    </div>
  );
}

function ModeTab({
  active,
  onClick,
  icon: Icon,
  label,
}: {
  active: boolean;
  onClick: () => void;
  icon: typeof Layers;
  label: string;
}) {
  return (
    <button
      onClick={onClick}
      className={
        "inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-sm transition-colors " +
        (active ? "bg-accent-faint text-accent" : "text-fg-muted hover:bg-surface-2 hover:text-fg")
      }
    >
      <Icon size={14} /> {label}
    </button>
  );
}

function Pre({ text }: { text: string }) {
  return (
    <pre className="max-h-[60vh] overflow-auto whitespace-pre-wrap break-words rounded-lg bg-bg p-3 font-mono text-xs leading-relaxed text-fg">
      {text}
    </pre>
  );
}
