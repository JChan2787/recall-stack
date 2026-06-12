"use client";
/**
 * Codex view — grouped by index, with per-index + per-entry enable toggles, entry
 * CRUD, keyword editing, and the curation warning for entries with ZERO inbound
 * codex_refs (unreachable by the primary pointer-follow path — only the lexical
 * sweep can reach them, and that's default-off, so they're effectively dark unless
 * deliberately hunted).
 *
 * Both gates are enforced service-side at recall-time; this just drives them. An
 * index toggle (Gate 2b) gates every entry under it regardless of the entry's own
 * toggle (Gate 2a) — surfaced visually so it's not a confusing silent override.
 */
import { useEffect, useState } from "react";
import { Trash2, Pencil, Check, X, AlertTriangle, Plus, Hash, Tag, Ban, Filter } from "lucide-react";
import { useStore } from "@/lib/store";
import { api } from "@/lib/api";
import { scopeNameError } from "@/lib/utils";
import { Badge, Button, Card, IconButton, Input, Select, Switch, Textarea } from "./ui";
import { GroupManageBar } from "./GroupManageBar";
import type { CodexEntry, SelectiveLogic } from "@/lib/schemas";

/** Human-readable gloss for each selective operator (used in the editor + read view). */
const LOGIC_LABEL: Record<SelectiveLogic, string> = {
  AND_ANY: "AND any secondary",
  AND_ALL: "AND all secondaries",
  NOT_ANY: "AND NOT any secondary",
  NOT_ALL: "AND NOT all secondaries",
};

export function CodexView() {
  const codex = useStore((s) => s.codex);
  const refreshCodex = useStore((s) => s.refreshCodex);
  const run = useStore((s) => s.run);
  // selected index drives the filter (mirrors Memories' scope-chip model)
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    if (!codex) refreshCodex();
  }, [codex, refreshCodex]);

  if (!codex) return <p className="text-sm text-fg-muted">loading…</p>;

  const indexes = Object.keys(codex.indexes);
  // group entries by index
  const byIndex: Record<string, CodexEntry[]> = {};
  for (const e of codex.entries) (byIndex[e.index] ||= []).push(e);
  for (const idx of indexes) byIndex[idx] ||= []; // include empty indexes

  const indexNames = Object.keys(byIndex);
  // resolve the active index: keep selection if still valid, else first available
  const active =
    selected && indexNames.includes(selected) ? selected : indexNames[0] ?? null;
  const activeEnabled = active ? codex.indexes[active]?.enabled ?? true : true;
  const activeEntries = active ? byIndex[active] ?? [] : [];

  return (
    <div className="space-y-4">
      {/* index selector — same chip model + styling as the Memories scope chips */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-sm text-fg-muted">Index:</span>
        {indexNames.length === 0 && (
          <span className="text-sm text-fg-muted">no indexes yet — add a Codex entry to create one</span>
        )}
        {indexNames.map((name) => (
          <button
            key={name}
            onClick={() => setSelected(name)}
            className={
              "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-sm transition-colors " +
              (name === active
                ? "border-accent bg-accent-faint text-accent"
                : "text-fg-muted hover:bg-surface-2 hover:text-fg")
            }
          >
            {!(codex.indexes[name]?.enabled ?? true) && (
              <Ban size={12} className="text-warn" />
            )}
            {name}
            <span className="opacity-60">{byIndex[name].length}</span>
          </button>
        ))}
        <NewIndex existing={indexNames} onCreated={setSelected} />
      </div>

      <SeedCodex defaultIndex={active ?? "default"} />

      {/* per-index gate, on the active chip's row (memory scopes have the sibling
          per-scope gate too)
          + group management (rename / type-to-confirm delete-with-children) */}
      {active && (
        <div className="flex flex-wrap items-center gap-2 rounded-lg border bg-surface px-3 py-2">
          <Hash size={14} className="text-fg-muted" />
          <span className="text-sm font-medium">{active}</span>
          {!activeEnabled && (
            <Badge tone="warn">gate off — gates all entries below</Badge>
          )}
          <div className="flex-1" />
          <span className="text-xs text-fg-muted">index gate</span>
          <Switch
            checked={activeEnabled}
            onCheckedChange={(v) =>
              run(
                "toggle index",
                () => api.codexIndexToggle({ index: active, enabled: v }),
                refreshCodex,
              )
            }
          />
          <span className="mx-1 h-5 w-px bg-border" />
          <GroupManageBar
            name={active}
            childCount={byIndex[active]?.length ?? 0}
            childNoun="entry"
            siblings={indexNames}
            onRename={(old, next) => api.codexRenameIndex({ old, new: next })}
            onDelete={(target) => api.codexDeleteIndex({ name: target })}
            afterMutate={async (next) => {
              await refreshCodex();
              const remaining = Object.keys(useStore.getState().codex?.indexes ?? {});
              setSelected(next && remaining.includes(next) ? next : remaining[0] ?? null);
            }}
          />
        </div>
      )}

      {active && activeEntries.length === 0 && (
        <p className="text-sm text-fg-muted">No entries in “{active}”.</p>
      )}

      <div className="space-y-2">
        {activeEntries.map((e) => (
          <CodexRow key={e.id} entry={e} indexEnabled={activeEnabled} />
        ))}
      </div>
    </div>
  );
}

/** "+ new index" — creates an empty Codex index (POST /codex/index) and selects
 *  it. Mirrors the Memories "+ new scope" chip (same validation rule). Lets a
 *  Codex grouping be pre-created before adding entries. */
function NewIndex({
  existing,
  onCreated,
}: {
  existing: string[];
  onCreated: (name: string) => void;
}) {
  const run = useStore((s) => s.run);
  const refreshCodex = useStore((s) => s.refreshCodex);
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");

  if (!open) {
    return (
      <Button variant="ghost" className="px-2 py-1 text-sm" onClick={() => setOpen(true)}>
        <Plus size={14} /> new index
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
      "create index",
      () => api.codexCreateIndex({ name: trimmed }),
      async () => {
        setName("");
        setOpen(false);
        await refreshCodex();
        onCreated(trimmed);
      },
    );
  };
  return (
    <span className="inline-flex items-center gap-1">
      <Input
        autoFocus
        className="h-7 w-36 py-1 text-sm"
        placeholder="index name…"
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

function CodexRow({ entry, indexEnabled }: { entry: CodexEntry; indexEnabled: boolean }) {
  const run = useStore((s) => s.run);
  const refreshCodex = useStore((s) => s.refreshCodex);

  const [editing, setEditing] = useState(false);
  const [content, setContent] = useState(entry.content);
  const [keywords, setKeywords] = useState(entry.keywords.join(", "));
  const [index, setIndex] = useState(entry.index);
  // selective (AND/NOT) sweep logic
  const [selective, setSelective] = useState(entry.selective);
  const [secondary, setSecondary] = useState(entry.secondary_keys.join(", "));
  const [logic, setLogic] = useState<SelectiveLogic>(entry.selective_logic);

  const orphan = entry.inbound_refs === 0;
  const effectivelyOff = !entry.enabled || !indexEnabled;

  return (
    <Card className={effectivelyOff ? "opacity-60" : ""}>
      <div className="flex items-start gap-3">
        <div className="pt-0.5">
          <Switch
            checked={entry.enabled}
            onCheckedChange={(v) =>
              run("toggle entry", () => api.codexToggle({ id: entry.id, enabled: v }), refreshCodex)
            }
          />
        </div>

        <div className="min-w-0 flex-1 space-y-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <code className="rounded bg-surface-2 px-1.5 py-0.5 text-xs text-accent">{entry.id}</code>
            {orphan ? (
              <Badge tone="warn" title="No memory anchors this entry — unreachable by pointer-follow. Only the (default-off) lexical sweep can reach it.">
                <AlertTriangle size={11} /> orphan · 0 anchors
              </Badge>
            ) : (
              <Badge tone="ok">{entry.inbound_refs} anchor{entry.inbound_refs === 1 ? "" : "s"}</Badge>
            )}
            {!entry.enabled && <Badge tone="warn">disabled</Badge>}
          </div>

          {editing ? (
            <div className="space-y-2">
              <Textarea rows={3} value={content} onChange={(e) => setContent(e.target.value)} />
              <div className="flex flex-wrap items-center gap-2">
                <div className="flex items-center gap-1.5">
                  <Tag size={13} className="text-fg-muted" />
                  <Input
                    className="w-56"
                    placeholder="keywords, comma-separated (sweep only)"
                    value={keywords}
                    onChange={(e) => setKeywords(e.target.value)}
                  />
                </div>
                <div className="flex items-center gap-1.5">
                  <Hash size={13} className="text-fg-muted" />
                  <Input
                    className="w-36"
                    placeholder="index"
                    value={index}
                    onChange={(e) => setIndex(e.target.value)}
                  />
                </div>
              </div>

              {/* selective (AND/NOT) sweep logic */}
              <div className="space-y-2 rounded-lg border border-accent/20 bg-surface-2/40 p-2.5">
                <div className="flex items-center gap-2">
                  <Filter size={13} className="text-fg-muted" />
                  <span className="text-xs font-medium">Selective logic</span>
                  <span className="text-xs text-fg-muted">
                    require secondary keys, not just a primary hit
                  </span>
                  <div className="flex-1" />
                  <Switch checked={selective} onCheckedChange={setSelective} />
                </div>
                {selective && (
                  <div className="flex flex-wrap items-center gap-2">
                    <Select
                      value={logic}
                      onChange={(e) => setLogic(e.target.value as SelectiveLogic)}
                    >
                      {(Object.keys(LOGIC_LABEL) as SelectiveLogic[]).map((k) => (
                        <option key={k} value={k}>
                          {LOGIC_LABEL[k]}
                        </option>
                      ))}
                    </Select>
                    <Input
                      className="w-72"
                      placeholder="secondary keys, comma-separated"
                      value={secondary}
                      onChange={(e) => setSecondary(e.target.value)}
                    />
                  </div>
                )}
                {selective && !secondary.trim() && (
                  <p className="text-xs text-warn">
                    No secondary keys — selective has no effect; the entry fires on primary alone.
                  </p>
                )}
              </div>
            </div>
          ) : (
            <>
              <p className="whitespace-pre-wrap break-words font-mono text-xs leading-relaxed">{entry.content}</p>
              {entry.keywords.length > 0 && (
                <div className="flex flex-wrap items-center gap-1">
                  <Tag size={11} className="text-fg-muted" />
                  {entry.keywords.map((k) => (
                    <Badge key={k} tone="neutral">{k}</Badge>
                  ))}
                </div>
              )}
              {entry.selective && entry.secondary_keys.length > 0 && (
                <div className="flex flex-wrap items-center gap-1">
                  <Filter size={11} className="text-accent" />
                  <Badge tone="ok">{LOGIC_LABEL[entry.selective_logic]}</Badge>
                  {entry.secondary_keys.map((k) => (
                    <Badge key={k} tone="neutral">{k}</Badge>
                  ))}
                </div>
              )}
            </>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-0.5">
          {editing ? (
            <>
              <IconButton
                title="Save"
                onClick={() =>
                  run(
                    "edit codex",
                    // Two writes: codexEdit (content/keywords/index) then
                    // codexSelective (the AND/NOT config — a separate store
                    // mutator). Chained so one Save persists everything.
                    async () => {
                      await api.codexEdit({
                        id: entry.id,
                        content,
                        keywords: keywords.split(",").map((k) => k.trim()).filter(Boolean),
                        index: index.trim() || entry.index,
                      });
                      return api.codexSelective({
                        id: entry.id,
                        selective,
                        secondary_keys: secondary.split(",").map((k) => k.trim()).filter(Boolean),
                        selective_logic: logic,
                      });
                    },
                    async () => { setEditing(false); await refreshCodex(); },
                  )
                }
              >
                <Check size={15} className="text-ok" />
              </IconButton>
              <IconButton title="Cancel" onClick={() => {
                setEditing(false);
                setContent(entry.content);
                setKeywords(entry.keywords.join(", "));
                setIndex(entry.index);
                setSelective(entry.selective);
                setSecondary(entry.secondary_keys.join(", "));
                setLogic(entry.selective_logic);
              }}>
                <X size={15} />
              </IconButton>
            </>
          ) : (
            <>
              <IconButton title="Edit" onClick={() => setEditing(true)}>
                <Pencil size={15} />
              </IconButton>
              <IconButton
                title="Delete"
                onClick={() =>
                  run("delete codex", () => api.codexDelete({ id: entry.id }), refreshCodex)
                }
              >
                <Trash2 size={15} className="text-danger" />
              </IconButton>
            </>
          )}
        </div>
      </div>
    </Card>
  );
}

function SeedCodex({ defaultIndex }: { defaultIndex: string }) {
  const run = useStore((s) => s.run);
  const refreshCodex = useStore((s) => s.refreshCodex);
  const [open, setOpen] = useState(false);
  const [id, setId] = useState("");
  const [content, setContent] = useState("");
  const [index, setIndex] = useState(defaultIndex);
  const [keywords, setKeywords] = useState("");

  // default the index field to the currently-selected index when the form opens
  useEffect(() => {
    if (open) setIndex(defaultIndex);
  }, [open, defaultIndex]);

  if (!open) {
    return (
      <Button variant="outline" onClick={() => setOpen(true)}>
        <Plus size={15} /> Add Codex entry
      </Button>
    );
  }
  return (
    <Card className="space-y-2 border-accent/30">
      <div className="flex flex-wrap gap-2">
        <Input className="w-56" placeholder="id (e.g. codex_atlas_runbook)" value={id} onChange={(e) => setId(e.target.value)} />
        <Input className="w-36" placeholder="index" value={index} onChange={(e) => setIndex(e.target.value)} />
      </div>
      <Textarea
        rows={3}
        placeholder="Precise payload — code, identifiers, a `read path.md` pointer…"
        value={content}
        onChange={(e) => setContent(e.target.value)}
      />
      <Input
        placeholder="keywords, comma-separated (lexical-sweep only — optional)"
        value={keywords}
        onChange={(e) => setKeywords(e.target.value)}
      />
      <div className="flex justify-end gap-2">
        <Button
          variant="primary"
          disabled={!id.trim() || !content.trim()}
          onClick={() =>
            run(
              "seed codex",
              () =>
                api
                  .seedCodex({
                    id: id.trim(),
                    content: content.trim(),
                    index: index.trim() || "default",
                    keywords: keywords.split(",").map((k) => k.trim()).filter(Boolean),
                  })
                  .then(() => ({ ok: true, note: "added" })),
              async () => {
                setId(""); setContent(""); setKeywords(""); setIndex("default"); setOpen(false);
                await refreshCodex();
              },
            )
          }
        >
          Add
        </Button>
        <Button variant="ghost" onClick={() => setOpen(false)}>Cancel</Button>
      </div>
      <p className="text-xs text-fg-muted">
        Pair this with a prose anchor memory (link it from the Memories tab) or it stays an orphan.
      </p>
    </Card>
  );
}
