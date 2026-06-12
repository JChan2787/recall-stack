"use client";
import { useEffect, useState } from "react";
import * as Tabs from "@radix-ui/react-tabs";
import { BrainCircuit, Database, BookMarked, Sliders, Eye, Plug, RefreshCw, Circle } from "lucide-react";
import { useStore } from "@/lib/store";
import { ThemeToggle } from "@/components/ThemeToggle";
import { Toasts } from "@/components/Toasts";
import { IconButton } from "@/components/ui";
import { MemoriesView } from "@/components/MemoriesView";
import { CodexView } from "@/components/CodexView";
import { ControlsView } from "@/components/ControlsView";
import { PreviewView } from "@/components/PreviewView";
import { ConnectionView } from "@/components/ConnectionView";
import { cn } from "@/lib/utils";

const TABS = [
  { id: "memories", label: "Memories", icon: Database },
  { id: "codex", label: "Codex", icon: BookMarked },
  { id: "controls", label: "Controls", icon: Sliders },
  { id: "preview", label: "Preview", icon: Eye },
  { id: "connection", label: "Connection", icon: Plug },
];

export default function Home() {
  const refreshAll = useStore((s) => s.refreshAll);
  const connStatus = useStore((s) => s.connStatus);
  const connError = useStore((s) => s.connError);
  const health = useStore((s) => s.health);
  const [tab, setTab] = useState("memories");

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const connected = connStatus !== "error" && health !== null;

  return (
    <div className="mx-auto flex min-h-screen max-w-5xl flex-col px-4 py-6">
      {/* header */}
      <header className="mb-6 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <BrainCircuit className="text-accent" size={22} />
          <div>
            <h1 className="text-lg font-semibold leading-tight">recall-stack</h1>
            <p className="text-xs text-fg-muted">memory &amp; codex curation</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <ConnDot connected={connected} status={connStatus} error={connError} health={health} />
          <IconButton onClick={refreshAll} title="Refresh all">
            <RefreshCw size={16} />
          </IconButton>
          <ThemeToggle />
        </div>
      </header>

      {!connected && (
        <div className="mb-6 rounded-xl border border-danger/40 bg-danger/5 p-4 text-sm">
          <p className="font-medium text-danger">Can&apos;t reach the recall service.</p>
          <p className="mt-1 text-fg-muted">
            Start it in a terminal:{" "}
            <code className="rounded bg-surface-2 px-1 py-0.5 text-xs">
              uvicorn src.api:app --host 127.0.0.1 --port 5560 --app-dir recall-stack
            </code>
            {connError && <span className="mt-1 block opacity-70">({connError})</span>}
          </p>
        </div>
      )}

      {/* tabs */}
      <Tabs.Root value={tab} onValueChange={setTab} className="flex flex-1 flex-col">
        <Tabs.List className="mb-5 flex gap-1 border-b">
          {TABS.map(({ id, label, icon: Icon }) => (
            <Tabs.Trigger
              key={id}
              value={id}
              className={cn(
                "flex items-center gap-1.5 border-b-2 px-3 py-2 text-sm font-medium transition-colors",
                "border-transparent text-fg-muted hover:text-fg",
                "data-[state=active]:border-accent data-[state=active]:text-fg",
              )}
            >
              <Icon size={15} />
              {label}
            </Tabs.Trigger>
          ))}
        </Tabs.List>

        <Tabs.Content value="memories"><MemoriesView /></Tabs.Content>
        <Tabs.Content value="codex"><CodexView /></Tabs.Content>
        <Tabs.Content value="controls"><ControlsView /></Tabs.Content>
        <Tabs.Content value="preview"><PreviewView /></Tabs.Content>
        <Tabs.Content value="connection"><ConnectionView /></Tabs.Content>
      </Tabs.Root>

      <Toasts />
    </div>
  );
}

function ConnDot({
  connected,
  status,
  health,
}: {
  connected: boolean;
  status: string;
  error: string | null;
  health: ReturnType<typeof useStore.getState>["health"];
}) {
  const embedReady = health?.embed_server === "ready";
  const color = !connected ? "text-danger" : embedReady ? "text-ok" : "text-warn";
  const label = !connected
    ? "service offline"
    : embedReady
      ? "service + embed ready"
      : "service up, embed not ready";
  return (
    <span className="flex items-center gap-1.5 text-xs text-fg-muted" title={label}>
      <Circle size={9} className={cn("fill-current", color, status === "loading" && "animate-pulse")} />
      <span className="hidden sm:inline">{label}</span>
    </span>
  );
}
