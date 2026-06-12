"use client";
/**
 * Memories view — per-scope browse + full per-memory curation.
 *
 * Backend enforces the toggles at recall-time already (the "storage ≠ retrieval"
 * landmine, adapted from SpindL, is handled service-side); this UI just drives the
 * endpoints.
 * Each row: enable switch, event-date (occurred), content, codex_refs link editor,
 * move-scope, delete. Mutations route through store.run → toast → reload the slice.
 */
import { useEffect, useState } from "react";
import {
  Link2,
  Trash2,
  Pencil,
  Check,
  X,
  FolderInput,
  Plus,
  Ban,
  Timer,
  SlidersHorizontal,
  AlertTriangle,
} from "lucide-react";
import { useStore } from "@/lib/store";
import { api } from "@/lib/api";
import { scopeNameError } from "@/lib/utils";
import { Badge, Button, Card, IconButton, Input, Slider, Switch, Textarea } from "./ui";
import { GroupManageBar } from "./GroupManageBar";
import type { Memory } from "@/lib/schemas";

export function MemoriesView() {
  const scopes = useStore((s) => s.scopes);
  const scopesEnabled = useStore((s) => s.scopesEnabled);
  const scopesErrors = useStore((s) => s.scopesErrors);
  const selectedScope = useStore((s) => s.selectedScope);
  const selectScope = useStore((s) => s.selectScope);
  const refreshScopes = useStore((s) => s.refreshScopes);
  const run = useStore((s) => s.run);
  const memories = useStore((s) => s.memories);
  const status = useStore((s) => s.memoriesStatus);

  const scopeNames = Object.keys(scopes);
  // A scope absent from the map defaults enabled (matches the backend).
  const isEnabled = (name: string) => scopesEnabled[name] ?? true;

  // After a rename/delete the group identity changed → refresh the scope list,
  // then select the renamed group (next) or, on delete (next=null), fall back to
  // the first remaining scope so the view never points at a dead name.
  const afterScopeMutate = async (next: string | null) => {
    await refreshScopes();
    const remaining = Object.keys(useStore.getState().scopes);
    const target = next && remaining.includes(next) ? next : remaining[0] ?? null;
    if (target) await selectScope(target);
  };

  return (
    <div className="space-y-4">
      {/* scope selector */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-sm text-fg-muted">Scope:</span>
        {scopeNames.length === 0 && (
          <span className="text-sm text-fg-muted">no scopes yet — add one →</span>
        )}
        {scopeNames.map((name) => (
          <button
            key={name}
            onClick={() => selectScope(name)}
            className={
              "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-sm transition-colors " +
              (name === selectedScope
                ? "border-accent bg-accent-faint text-accent"
                : "text-fg-muted hover:bg-surface-2 hover:text-fg")
            }
          >
            {!isEnabled(name) && <Ban size={12} className="text-warn" />}
            {name}
            {scopesErrors[name] ? (
              // Listed-but-unreadable (count sentinel -1): show the
              // warn triangle, not a bogus number; full error on the bar below.
              <AlertTriangle size={12} className="text-warn" />
            ) : (
              <span className="opacity-60">{scopes[name]}</span>
            )}
          </button>
        ))}
        <NewScope existing={scopeNames} />
      </div>

      {/* group management for the active scope: recall gate + rename +
          type-to-confirm delete. The gate is store-resident & hot-reloaded, so a
          flip takes effect on the next recall with NO service restart. */}
      {selectedScope && (
        <div className="flex flex-wrap items-center gap-2 rounded-lg border bg-surface px-3 py-2">
          <span className="text-sm font-medium">{selectedScope}</span>
          {scopesErrors[selectedScope] ? (
            <Badge tone="warn" title={scopesErrors[selectedScope]}>
              unreadable — {scopesErrors[selectedScope].slice(0, 80)}
            </Badge>
          ) : (
            <span className="text-xs text-fg-muted">{scopes[selectedScope] ?? 0} memories</span>
          )}
          {!isEnabled(selectedScope) && (
            <Badge tone="warn">gate off — excluded from recall</Badge>
          )}
          <div className="flex-1" />
          <span className="text-xs text-fg-muted">recall gate</span>
          <Switch
            checked={isEnabled(selectedScope)}
            onCheckedChange={(v) =>
              run(
                "toggle scope",
                () => api.toggleScope({ name: selectedScope, enabled: v }),
                refreshScopes,
              )
            }
          />
          <span className="mx-1 h-5 w-px bg-border" />
          <GroupManageBar
            name={selectedScope}
            childCount={scopes[selectedScope] ?? 0}
            childNoun="memory"
            siblings={scopeNames}
            onRename={(old, next) => api.renameScope({ old, new: next })}
            onDelete={(target) => api.deleteScope({ name: target })}
            afterMutate={afterScopeMutate}
          />
        </div>
      )}

      <SeedMemory scopeNames={scopeNames} />

      {status === "loading" && <p className="text-sm text-fg-muted">loading…</p>}
      {status === "idle" && memories.length === 0 && selectedScope && (
        <p className="text-sm text-fg-muted">No memories in “{selectedScope}”.</p>
      )}

      <div className="space-y-3">
        {memories.map((m) => (
          <MemoryRow
            key={m.id}
            mem={m}
            scope={selectedScope!}
            otherScopes={scopeNames}
            siblings={memories}
          />
        ))}
      </div>
    </div>
  );
}

/** "+ New scope" — creates an EMPTY scope (POST /scope) and selects it. Lets a
 *  scope taxonomy (project-notes/reference/…) be pre-built before any memory exists —
 *  the chicken-and-egg fix (you can't seed without a scope; a scope used to need
 *  a seed to exist). */
function NewScope({ existing }: { existing: string[] }) {
  const run = useStore((s) => s.run);
  const refreshScopes = useStore((s) => s.refreshScopes);
  const selectScope = useStore((s) => s.selectScope);
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");

  if (!open) {
    return (
      <Button variant="ghost" className="px-2 py-1 text-sm" onClick={() => setOpen(true)}>
        <Plus size={14} /> new scope
      </Button>
    );
  }
  const trimmed = name.trim();
  const dup = existing.includes(trimmed);
  const nameErr = trimmed ? scopeNameError(trimmed) : null;
  const invalid = !trimmed || dup || !!nameErr;
  const submit = () => {
    if (invalid) return;
    run(
      "create scope",
      () => api.createScope({ name: trimmed }),
      async () => {
        setName("");
        setOpen(false);
        await refreshScopes();
        await selectScope(trimmed);
      },
    );
  };
  return (
    <span className="inline-flex items-center gap-1">
      <Input
        autoFocus
        className="h-7 w-36 py-1 text-sm"
        placeholder="scope name…"
        value={name}
        onChange={(e) => setName(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") submit();
          if (e.key === "Escape") { setOpen(false); setName(""); }
        }}
      />
      <IconButton title="Create" onClick={submit} disabled={invalid}>
        <Check size={15} className="text-ok" />
      </IconButton>
      <IconButton title="Cancel" onClick={() => { setOpen(false); setName(""); }}>
        <X size={15} />
      </IconButton>
      {dup && <span className="text-xs text-warn">exists</span>}
      {!dup && nameErr && <span className="text-xs text-warn">{nameErr}</span>}
    </span>
  );
}

function SeedMemory({ scopeNames }: { scopeNames: string[] }) {
  const selectedScope = useStore((s) => s.selectedScope);
  const run = useStore((s) => s.run);
  const refreshMemories = useStore((s) => s.refreshMemories);
  const refreshScopes = useStore((s) => s.refreshScopes);
  const selectScope = useStore((s) => s.selectScope);
  const [open, setOpen] = useState(false);
  const [scope, setScope] = useState(selectedScope ?? "");
  const [content, setContent] = useState("");
  const [occurred, setOccurred] = useState("");
  const [title, setTitle] = useState("");
  const [report, setReport] = useState("");

  // default the scope field to the selected scope when the form opens
  useEffect(() => {
    if (open) setScope(selectedScope ?? "");
  }, [open, selectedScope]);

  if (!open) {
    return (
      <Button variant="outline" onClick={() => setOpen(true)}>
        <Plus size={15} /> Add memory
      </Button>
    );
  }
  const targetScope = scope.trim();
  const isNewScope = targetScope.length > 0 && !scopeNames.includes(targetScope);
  // Only validate the NAME when it's a NEW scope (existing scopes already passed
  // the rule at creation). Blocks the spaced-name 400 before the round-trip.
  const scopeErr = isNewScope ? scopeNameError(targetScope) : null;
  return (
    <Card className="space-y-2 border-accent/30">
      <Input
        placeholder="title (curation label, optional)"
        value={title}
        onChange={(e) => setTitle(e.target.value)}
      />
      <Textarea
        rows={2}
        placeholder="Prose memory (the casual phrasing you'd search with)…"
        value={content}
        onChange={(e) => setContent(e.target.value)}
      />
      <div className="flex flex-wrap items-center gap-2">
        <Input
          className="max-w-44"
          placeholder="scope (type new to create)"
          value={scope}
          onChange={(e) => setScope(e.target.value)}
          list="seed-scope-list"
        />
        <datalist id="seed-scope-list">
          {scopeNames.map((n) => (
            <option key={n} value={n} />
          ))}
        </datalist>
        {isNewScope && !scopeErr && <Badge tone="accent">new scope</Badge>}
        {scopeErr && <span className="text-xs text-warn">{scopeErr}</span>}
        <Input
          className="max-w-44"
          placeholder="occurred (e.g. 2026-04-12, optional)"
          value={occurred}
          onChange={(e) => setOccurred(e.target.value)}
        />
        <Input
          className="max-w-36"
          placeholder="report # (optional)"
          value={report}
          onChange={(e) => setReport(e.target.value)}
        />
        <div className="flex-1" />
        <Button
          variant="primary"
          disabled={!content.trim() || !targetScope || !!scopeErr}
          onClick={() =>
            run(
              "seed memory",
              () =>
                // /seed creates the scope on the fly if it doesn't exist (add →
                // open_scope → get_or_create_collection). Free-typing a new name
                // here is the inline scope-creation path.
                api
                  .seedMemory({
                    scope: targetScope,
                    content: content.trim(),
                    occurred: occurred.trim() || null,
                    title: title.trim() || null,
                    report: report.trim() || null,
                  })
                  .then(() => ({
                    ok: true,
                    note: isNewScope ? `added (new scope "${targetScope}")` : "added",
                  })),
              async () => {
                setContent("");
                setOccurred("");
                setTitle("");
                setReport("");
                setOpen(false);
                await refreshScopes();
                await selectScope(targetScope);
                await refreshMemories();
              },
            )
          }
        >
          Add
        </Button>
        <Button variant="ghost" onClick={() => setOpen(false)}>
          Cancel
        </Button>
      </div>
    </Card>
  );
}

function MemoryRow({
  mem,
  scope,
  otherScopes,
  siblings,
}: {
  mem: Memory;
  scope: string;
  otherScopes: string[];
  siblings: Memory[];
}) {
  const run = useStore((s) => s.run);
  const refreshMemories = useStore((s) => s.refreshMemories);
  const refreshScopes = useStore((s) => s.refreshScopes);
  const refreshCodex = useStore((s) => s.refreshCodex);

  const enabled = mem.metadata.enabled ?? true;
  const occurred = mem.metadata.occurred ?? null;
  const refs = mem.metadata.codex_refs ?? [];
  const title = mem.metadata.title ?? null;
  const report = mem.metadata.report ?? null;
  const gateOn = mem.metadata.gate_on ?? null; // gate target A's uid, or null (ungated)
  const floor = mem.metadata.relevance_floor ?? null; // own relevance bar, or null (global)

  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(mem.content);
  const [editOccurred, setEditOccurred] = useState(occurred ?? "");
  const [editTitle, setEditTitle] = useState(title ?? "");
  const [editReport, setEditReport] = useState(report ?? "");
  const [showLinks, setShowLinks] = useState(false);
  const [showGate, setShowGate] = useState(false);
  const [showFloor, setShowFloor] = useState(false);
  const [moveOpen, setMoveOpen] = useState(false);

  const reloadAll = async () => {
    await refreshMemories();
    await refreshScopes();
    await refreshCodex(); // inbound_refs counts depend on memory refs
  };

  return (
    <Card className={enabled ? "" : "opacity-60"}>
      <div className="flex items-start gap-3">
        <div className="pt-0.5">
          <Switch
            checked={enabled}
            onCheckedChange={(v) =>
              run(
                "toggle memory",
                () => api.memoryMeta({ scope, id: mem.id, enabled: v }),
                refreshMemories,
              )
            }
          />
        </div>

        <div className="min-w-0 flex-1 space-y-2">
          {title && !editing && (
            <h3 className="text-sm font-semibold leading-tight">{title}</h3>
          )}
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge tone={occurred ? "accent" : "neutral"}>
              {occurred || "date unknown"}
            </Badge>
            {report && (
              <Badge tone="neutral" title="source session / report">
                #{report}
              </Badge>
            )}
            {refs.map((r) => (
              <Badge key={r} tone="accent" title="anchors this Codex entry">
                <Link2 size={11} /> {r}
              </Badge>
            ))}
            {gateOn && (
              <Badge tone="accent" title="gated — ships only inside another memory's window">
                <Timer size={11} /> gated
              </Badge>
            )}
            {floor != null && (
              <Badge tone="accent" title="carries its own relevance floor — judged against max(global, floor) when the floor mode is on">
                <SlidersHorizontal size={11} /> floor {floor.toFixed(2)}
              </Badge>
            )}
            {!enabled && <Badge tone="warn">disabled</Badge>}
          </div>

          {editing ? (
            <div className="space-y-2">
              <Input
                placeholder="title (curation label, optional)"
                value={editTitle}
                onChange={(e) => setEditTitle(e.target.value)}
              />
              <Textarea rows={3} value={draft} onChange={(e) => setDraft(e.target.value)} />
              <div className="flex flex-wrap items-center gap-2">
                <Input
                  className="max-w-44"
                  placeholder="occurred (blank = unknown)"
                  value={editOccurred}
                  onChange={(e) => setEditOccurred(e.target.value)}
                />
                <Input
                  className="max-w-44"
                  placeholder="report # (provenance, optional)"
                  value={editReport}
                  onChange={(e) => setEditReport(e.target.value)}
                />
                <div className="flex-1" />
                <IconButton
                  title="Save"
                  onClick={async () => {
                    // content edit re-keys (content-hash id) → do it first, then meta
                    if (draft.trim() !== mem.content) {
                      await run("edit content", () =>
                        api.memoryEdit({ scope, id: mem.id, content: draft.trim() }),
                      );
                    }
                    // Meta edits are in-place against the CURRENT id, so they only
                    // apply when content is unchanged. After a content re-key the new
                    // id carries the old metadata (edit_content preserves it), and the
                    // row reloads — so edit labels/date in a separate pass after a text
                    // edit. Send only the fields that actually changed.
                    const metaChange: Record<string, string> = {};
                    if (editOccurred !== (occurred ?? "")) metaChange.occurred = editOccurred.trim();
                    if (editTitle !== (title ?? "")) metaChange.title = editTitle.trim();
                    if (editReport !== (report ?? "")) metaChange.report = editReport.trim();
                    if (draft.trim() === mem.content && Object.keys(metaChange).length) {
                      await run("edit metadata", () =>
                        api.memoryMeta({ scope, id: mem.id, ...metaChange }),
                      );
                    }
                    setEditing(false);
                    await reloadAll();
                  }}
                >
                  <Check size={16} className="text-ok" />
                </IconButton>
                <IconButton title="Cancel" onClick={() => { setEditing(false); setDraft(mem.content); }}>
                  <X size={16} />
                </IconButton>
              </div>
              <p className="text-xs text-fg-muted">
                Editing the text re-keys the memory (content is its ID). Change the
                title / date / report separately if you also edit text.
              </p>
            </div>
          ) : (
            <p className="whitespace-pre-wrap break-words text-sm leading-relaxed">{mem.content}</p>
          )}

          {showLinks && !editing && (
            <CodexRefEditor scope={scope} mem={mem} onDone={reloadAll} />
          )}

          {showGate && !editing && (
            <GateDrawer scope={scope} mem={mem} siblings={siblings} onDone={reloadAll} />
          )}

          {showFloor && !editing && (
            <FloorDrawer scope={scope} mem={mem} onDone={reloadAll} />
          )}

          {moveOpen && !editing && (
            <div className="flex flex-wrap items-center gap-1.5 pt-1">
              <span className="text-xs text-fg-muted">move to:</span>
              {otherScopes
                .filter((s) => s !== scope)
                .map((dst) => (
                  <Button
                    key={dst}
                    variant="outline"
                    className="px-2 py-1 text-xs"
                    onClick={() =>
                      run(
                        "move memory",
                        () => api.memoryMove({ src_scope: scope, id: mem.id, dst_scope: dst }),
                        async () => { setMoveOpen(false); await reloadAll(); },
                      )
                    }
                  >
                    {dst}
                  </Button>
                ))}
              {otherScopes.filter((s) => s !== scope).length === 0 && (
                <span className="text-xs text-fg-muted">(no other scopes)</span>
              )}
            </div>
          )}
        </div>

        {/* row actions */}
        {!editing && (
          <div className="flex shrink-0 items-center gap-0.5">
            <IconButton title="Edit title / text / date / report" onClick={() => { setEditing(true); setDraft(mem.content); setEditOccurred(occurred ?? ""); setEditTitle(title ?? ""); setEditReport(report ?? ""); }}>
              <Pencil size={15} />
            </IconButton>
            <IconButton title="Link to Codex entries" onClick={() => setShowLinks((v) => !v)}>
              <Link2 size={15} className={refs.length ? "text-accent" : ""} />
            </IconButton>
            <IconButton title="Conditional gate" onClick={() => setShowGate((v) => !v)}>
              <Timer size={15} className={gateOn ? "text-accent" : ""} />
            </IconButton>
            <IconButton title="Relevance floor" onClick={() => setShowFloor((v) => !v)}>
              <SlidersHorizontal size={15} className={floor != null ? "text-accent" : ""} />
            </IconButton>
            <IconButton title="Move to another scope" onClick={() => setMoveOpen((v) => !v)}>
              <FolderInput size={15} />
            </IconButton>
            <IconButton
              title="Delete"
              onClick={() =>
                run(
                  "delete memory",
                  () => api.memoryDelete({ scope, id: mem.id }),
                  reloadAll,
                )
              }
            >
              <Trash2 size={15} className="text-danger" />
            </IconButton>
          </div>
        )}
      </div>
    </Card>
  );
}

/** codex_refs editor — multi-select the memory's anchor links against all Codex entries. */
function CodexRefEditor({
  scope,
  mem,
  onDone,
}: {
  scope: string;
  mem: Memory;
  onDone: () => Promise<void>;
}) {
  const codex = useStore((s) => s.codex);
  const refreshCodex = useStore((s) => s.refreshCodex);
  const run = useStore((s) => s.run);
  const [sel, setSel] = useState<string[]>(mem.metadata.codex_refs ?? []);

  useEffect(() => {
    if (!codex) refreshCodex();
  }, [codex, refreshCodex]);

  const entries = codex?.entries ?? [];
  const toggle = (id: string) =>
    setSel((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]));

  return (
    <div className="rounded-lg border border-accent/30 bg-surface-2/50 p-2.5">
      <p className="mb-2 flex items-center gap-1.5 text-xs text-fg-muted">
        <Link2 size={12} /> Codex anchors — which precise entries this prose unlocks
      </p>
      {entries.length === 0 ? (
        <p className="text-xs text-fg-muted">No Codex entries exist yet.</p>
      ) : (
        <div className="flex flex-wrap gap-1.5">
          {entries.map((e) => (
            <button
              key={e.id}
              onClick={() => toggle(e.id)}
              className={
                "rounded-md border px-2 py-1 text-xs transition-colors " +
                (sel.includes(e.id)
                  ? "border-accent bg-accent-faint text-accent"
                  : "text-fg-muted hover:bg-surface-2")
              }
              title={e.content}
            >
              {e.id}
            </button>
          ))}
        </div>
      )}
      <div className="mt-2 flex justify-end gap-2">
        <Button
          variant="primary"
          className="px-2 py-1 text-xs"
          onClick={() =>
            run(
              "save links",
              () => api.memoryMeta({ scope, id: mem.id, codex_refs: sel }),
              onDone,
            )
          }
        >
          Save links
        </Button>
      </div>
    </div>
  );
}

/**
 * Gate drawer — set/clear a memory's conditional gate. The memory (B)
 * becomes eligible to ship ONLY inside the turn-window the chosen gate-memory (A)
 * opens; outside it, B is suppressed regardless of relevance (a pure FILTER).
 *
 * gate_on stores A's STABLE mem_uid (survives A's text edits) but the picker shows
 * a human label (title or content snippet). Self is excluded (no self-gate). The
 * picker is scoped to the visible memories for now (single-gate); cross-scope
 * targets are a later nicety. The ONE per-memory dial is the window length Y —
 * explicit chips: "global default" stores no override (save sends 0, the clear),
 * "custom" opens the Floor-drawer slider+number idiom; the window is [X+1, X+Y] —
 * B fires the turn after A, and the lead-in is FIXED at 1 (by design, not a
 * control). A referential-integrity reject (dangling / self / cycle / bad Y)
 * surfaces as a toast via the error detail — never silently.
 */
function GateDrawer({
  scope,
  mem,
  siblings,
  onDone,
}: {
  scope: string;
  mem: Memory;
  siblings: Memory[];
  onDone: () => Promise<void>;
}) {
  const run = useStore((s) => s.run);
  const health = useStore((s) => s.health);
  const selfUid = mem.metadata.mem_uid ?? null;
  const [gateOn, setGateOn] = useState<string>(mem.metadata.gate_on ?? "");

  // Window control (rebuilt from a faint free-text box into the Floor drawer's
  // slider+number idiom, matching the neighboring controls). The choice
  // is EXPLICIT chips: "global default" (no override stored — save sends 0,
  // the clear) vs "custom" (slider + number, save sends the value). What the
  // chips show is exactly what's stored.
  const globalWindow = health?.gate?.default_window ?? 5;
  const currentOverride = mem.metadata.gate_window ?? null;
  const [useCustom, setUseCustom] = useState<boolean>(currentOverride != null);
  const [local, setLocal] = useState<number>(currentOverride ?? globalWindow);
  const [text, setText] = useState<string>(String(currentOverride ?? globalWindow));

  // Re-hydrate when the saved override changes under us (save → reload).
  useEffect(() => {
    setUseCustom(currentOverride != null);
    const v = currentOverride ?? globalWindow;
    setLocal(v);
    setText(String(v));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentOverride]);

  function setBothWindow(v: number) {
    const clamped = Math.max(1, Math.min(50, Math.round(v)));
    setLocal(clamped);
    setText(String(clamped));
  }
  function commitWindowText() {
    const parsed = parseInt(text, 10);
    if (Number.isNaN(parsed)) {
      setText(String(local));
      return;
    }
    setBothWindow(parsed);
  }

  // Live OPEN/CLOSED status for THIS memory's gate (from /gates). Lazy-loaded.
  const [status, setStatus] = useState<{ open: boolean; dangling?: boolean; reason?: string } | null>(null);
  useEffect(() => {
    let alive = true;
    if (!mem.metadata.gate_on) {
      setStatus(null);
      return;
    }
    api
      .gates()
      .then((g) => {
        if (!alive) return;
        const row = g.gated_memories.find((m) => m.mem_uid === selfUid);
        setStatus(row ? { open: row.open, dangling: row.dangling, reason: row.reason } : null);
      })
      .catch(() => {/* gate disabled or unreachable — no badge */});
    return () => {
      alive = false;
    };
  }, [mem.metadata.gate_on, selfUid]);

  // The pickable gate-memories: every visible sibling that has a uid and isn't self.
  const candidates = siblings.filter((s) => s.metadata.mem_uid && s.metadata.mem_uid !== selfUid);
  const label = (s: Memory) =>
    s.metadata.title || (s.content.length > 48 ? s.content.slice(0, 48) + "…" : s.content);

  const save = () => {
    const body: { scope: string; id: string; gate_on?: string; gate_window?: number | null } = {
      scope,
      id: mem.id,
      gate_on: gateOn || "", // "" clears the gate (→ ungated)
    };
    if (gateOn) {
      // window Y is the only per-memory dial. "custom" → save the override;
      // "global default" → 0 = CLEAR it (the wire's null means
      // "untouched" and would strand a previously-saved override forever).
      body.gate_window = useCustom ? local : 0;
    }
    run("save gate", () => api.memoryMeta(body), onDone);
  };

  return (
    <div className="rounded-lg border border-accent/30 bg-surface-2/50 p-2.5">
      <p className="mb-2 flex items-center gap-1.5 text-xs text-fg-muted">
        <Timer size={12} /> Conditional gate — this memory ships only inside the
        window opened by another memory firing
        {status && (
          <Badge tone={status.dangling ? "warn" : status.open ? "accent" : "neutral"}>
            {status.dangling ? "dangling — target deleted" : status.open ? "OPEN" : "CLOSED"}
          </Badge>
        )}
      </p>

      {candidates.length === 0 ? (
        <p className="text-xs text-fg-muted">
          No other memories in this scope to gate on. (The gate target must carry a
          mem_uid — every memory created from this release on does.)
        </p>
      ) : (
        <>
          <p className="mb-1 text-xs text-fg-muted">gate on (the memory whose firing opens the window):</p>
          <div className="flex flex-wrap gap-1.5">
            <button
              onClick={() => setGateOn("")}
              className={
                "rounded-md border px-2 py-1 text-xs transition-colors " +
                (!gateOn ? "border-accent bg-accent-faint text-accent" : "text-fg-muted hover:bg-surface-2")
              }
            >
              none (ungated)
            </button>
            {candidates.map((s) => (
              <button
                key={s.metadata.mem_uid}
                onClick={() => setGateOn(s.metadata.mem_uid!)}
                title={s.content}
                className={
                  "rounded-md border px-2 py-1 text-xs transition-colors " +
                  (gateOn === s.metadata.mem_uid
                    ? "border-accent bg-accent-faint text-accent"
                    : "text-fg-muted hover:bg-surface-2")
                }
              >
                {label(s)}
              </button>
            ))}
          </div>

          {gateOn && (
            <div className="mt-2 space-y-1.5">
              <p className="flex items-center gap-1.5 text-xs text-fg-muted">
                window length (turns B stays eligible after A fires)
                {currentOverride != null && <Badge tone="accent">override {currentOverride}</Badge>}
              </p>
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  onClick={() => setUseCustom(false)}
                  className={
                    "rounded-md border px-2 py-1 text-xs transition-colors " +
                    (!useCustom ? "border-accent bg-accent-faint text-accent" : "text-fg-muted hover:bg-surface-2")
                  }
                >
                  global default ({globalWindow})
                </button>
                <button
                  onClick={() => setUseCustom(true)}
                  className={
                    "rounded-md border px-2 py-1 text-xs transition-colors " +
                    (useCustom ? "border-accent bg-accent-faint text-accent" : "text-fg-muted hover:bg-surface-2")
                  }
                >
                  custom
                </button>
              </div>
              {useCustom && (
                <div className="flex items-center gap-3">
                  <div className="flex-1">
                    <Slider value={local} onValueChange={setLocal} onCommit={setBothWindow} min={1} max={50} step={1} />
                  </div>
                  <Input
                    type="number"
                    min={1}
                    max={50}
                    step={1}
                    value={text}
                    onChange={(e) => setText(e.target.value)}
                    onBlur={commitWindowText}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") commitWindowText();
                    }}
                    className="w-20 text-center font-mono"
                  />
                </div>
              )}
              <p className="text-[11px] text-fg-muted">
                B is eligible the turn after A fires, through this many turns.
              </p>
            </div>
          )}
        </>
      )}

      <div className="mt-2 flex justify-end gap-2">
        <Button variant="primary" className="px-2 py-1 text-xs" onClick={save}>
          Save gate
        </Button>
      </div>
    </div>
  );
}

/**
 * Floor drawer — set/clear a memory's own relevance floor. FLOOR
 * semantics: recall judges this memory against max(global, floor) — the floor can
 * only TIGHTEN this memory's bar, never loosen it, and raising the global auto-
 * lifts every floor below it. Value-presence is the opt-in (NO per-memory toggle —
 * the ONE switch is the Global/Per-Memory mode on the Controls threshold card).
 * Clearing sends 0 (the max() identity — a 0 floor IS no floor; a
 * float has no "" sentinel). Honesty badges: the drawer warns when the floor mode
 * is OFF (the value would lie dormant) and when the dialed value is ≤ the live
 * global (inactive — max() picks global), so the control can never silently do
 * nothing.
 */
function FloorDrawer({
  scope,
  mem,
  onDone,
}: {
  scope: string;
  mem: Memory;
  onDone: () => Promise<void>;
}) {
  const run = useStore((s) => s.run);
  const health = useStore((s) => s.health);
  const globalThreshold = health?.relevance_threshold ?? 0.3;
  const floorModeOn = health?.relevance_floor_enabled ?? false;
  const current = mem.metadata.relevance_floor ?? null;

  // Start at the saved floor; for a NEW floor start at the global bar — dragging
  // up from there is the natural "tighten this memory" motion, and the inactive
  // badge teaches that at-or-below global the floor does nothing.
  const [local, setLocal] = useState<number>(current ?? globalThreshold);
  const [text, setText] = useState<string>((current ?? globalThreshold).toFixed(2));

  // Re-hydrate when the saved value changes under us (save → reload).
  useEffect(() => {
    const v = current ?? globalThreshold;
    setLocal(v);
    setText(v.toFixed(2));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [current]);

  const inactive = local <= globalThreshold;

  function setBoth(v: number) {
    const clamped = Math.max(0.01, Math.min(1, v));
    setLocal(clamped);
    setText(clamped.toFixed(2));
  }
  function commitText() {
    const parsed = parseFloat(text);
    if (Number.isNaN(parsed)) {
      setText(local.toFixed(2));
      return;
    }
    setBoth(parsed);
  }

  const save = () =>
    run(
      "save floor",
      () => api.memoryMeta({ scope, id: mem.id, relevance_floor: local }),
      onDone,
    );
  const clear = () =>
    run(
      "clear floor",
      // 0 clears — the max() identity: a 0 floor is definitionally no floor.
      () => api.memoryMeta({ scope, id: mem.id, relevance_floor: 0 }),
      onDone,
    );

  return (
    <div className="rounded-lg border border-accent/30 bg-surface-2/50 p-2.5">
      <p className="mb-2 flex items-center gap-1.5 text-xs text-fg-muted">
        <SlidersHorizontal size={12} /> Relevance floor — this memory&apos;s own bar:
        it ships only if it clears <code className="rounded bg-surface-2 px-1">max(global, floor)</code>
        {current != null && <Badge tone="accent">set {current.toFixed(2)}</Badge>}
        {!floorModeOn && (
          <Badge tone="warn" title="flip the Per-memory floors switch on the Controls threshold card">
            floor mode off — dormant
          </Badge>
        )}
      </p>

      <div className="flex items-center gap-3">
        <div className="flex-1">
          <Slider value={local} onValueChange={setLocal} onCommit={setBoth} />
        </div>
        <Input
          type="number"
          min={0.01}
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

      <div className="mt-2 flex items-center gap-2">
        <span className="text-[11px] text-fg-muted">
          cutoff distance ≤ {(1 - local).toFixed(2)} · global is {globalThreshold.toFixed(2)}
        </span>
        {inactive && (
          <Badge tone="neutral" title="a floor at or below the global does nothing — max() picks the global; drag above it to bite">
            inactive — ≤ global
          </Badge>
        )}
        <div className="flex-1" />
        {current != null && (
          <Button variant="ghost" className="px-2 py-1 text-xs" onClick={clear}>
            <X size={13} /> Clear floor
          </Button>
        )}
        <Button variant="primary" className="px-2 py-1 text-xs" onClick={save}>
          Save floor
        </Button>
      </div>
    </div>
  );
}
