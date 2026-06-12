"use client";
/**
 * GroupManageBar — shared rename + type-to-confirm delete for a "group" (a memory
 * SCOPE or a Codex INDEX). Both are named containers of children; the only
 * difference is the substrate (Chroma collection vs JSON key), which lives behind
 * the injected `onRename` / `onDelete` callbacks. This component owns only the UI:
 * the inline rename editor and the GitHub-style type-to-confirm delete.
 *
 * Delete is `rm -rf` — irreversible, takes every child with it — so the delete
 * button does NOT arm until the user types the group's exact name into the confirm
 * box. That friction is deliberate (accidental data destruction is the worst failure
 * mode; a misclick here is unrecoverable). Rename rejects on collision server-side; the
 * UI also blocks an obviously-taken name before the round-trip.
 */
import { useState } from "react";
import { Pencil, Trash2, Check, X, AlertTriangle } from "lucide-react";
import { useStore } from "@/lib/store";
import { scopeNameError } from "@/lib/utils";
import { Badge, Button, IconButton, Input } from "./ui";
import type { Ok } from "@/lib/schemas";

export function GroupManageBar({
  name,
  childCount,
  childNoun,
  siblings,
  onRename,
  onDelete,
  afterMutate,
}: {
  /** the active group's name */
  name: string;
  /** how many children it holds (memories / entries) — drives the delete warning */
  childCount: number;
  /** singular noun for children, e.g. "memory" / "entry" */
  childNoun: string;
  /** all group names (for the rename collision pre-check) */
  siblings: string[];
  onRename: (old: string, next: string) => Promise<Ok>;
  onDelete: (target: string) => Promise<Ok>;
  /** refresh + reselect after a successful mutation (group identity changed) */
  afterMutate: (nextSelected: string | null) => Promise<void>;
}) {
  const run = useStore((s) => s.run);
  const [mode, setMode] = useState<"idle" | "rename" | "delete">("idle");
  const [renameVal, setRenameVal] = useState(name);
  const [confirmVal, setConfirmVal] = useState("");

  const reset = () => {
    setMode("idle");
    setRenameVal(name);
    setConfirmVal("");
  };

  // ── rename ──────────────────────────────────────────────────────────
  const next = renameVal.trim();
  const renameDup = next !== name && siblings.includes(next);
  const renameErr = next ? scopeNameError(next) : null;
  const renameInvalid = !next || next === name || renameDup || !!renameErr;
  const doRename = () => {
    if (renameInvalid) return;
    run(
      "rename group",
      () => onRename(name, next),
      async () => {
        reset();
        await afterMutate(next); // select the renamed group
      },
    );
  };

  // ── delete (type-to-confirm) ────────────────────────────────────────
  const confirmMatches = confirmVal === name;
  const doDelete = () => {
    if (!confirmMatches) return;
    run(
      "delete group",
      () => onDelete(name),
      async () => {
        reset();
        await afterMutate(null); // selection cleared; parent picks a fallback
      },
    );
  };

  if (mode === "rename") {
    return (
      <div className="flex flex-wrap items-center gap-2 rounded-lg border bg-surface px-3 py-2">
        <Pencil size={14} className="text-fg-muted" />
        <Input
          autoFocus
          className="h-7 w-48 py-1 text-sm"
          value={renameVal}
          onChange={(e) => setRenameVal(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") doRename();
            if (e.key === "Escape") reset();
          }}
        />
        <IconButton title="Save rename" onClick={doRename} disabled={renameInvalid}>
          <Check size={15} className="text-ok" />
        </IconButton>
        <IconButton title="Cancel" onClick={reset}>
          <X size={15} />
        </IconButton>
        {renameDup && <span className="text-xs text-warn">name taken</span>}
        {!renameDup && renameErr && <span className="text-xs text-warn">{renameErr}</span>}
      </div>
    );
  }

  if (mode === "delete") {
    return (
      <div className="space-y-2 rounded-lg border border-danger/40 bg-danger/5 px-3 py-2">
        <div className="flex items-center gap-2 text-sm">
          <AlertTriangle size={14} className="text-danger" />
          <span className="font-medium text-danger">Delete “{name}”</span>
          {childCount > 0 ? (
            <Badge tone="danger">
              {childCount} {childNoun}
              {childCount === 1 ? "" : childNoun.endsWith("y") ? " (ies)" : "s"} — irreversible
            </Badge>
          ) : (
            <Badge tone="warn">empty</Badge>
          )}
        </div>
        <p className="text-xs text-fg-muted">
          This permanently removes the group and everything in it. Type{" "}
          <code className="rounded bg-surface-2 px-1 text-accent">{name}</code> to confirm.
        </p>
        <div className="flex flex-wrap items-center gap-2">
          <Input
            autoFocus
            className="h-7 w-48 py-1 text-sm"
            placeholder="type the name…"
            value={confirmVal}
            onChange={(e) => setConfirmVal(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") doDelete();
              if (e.key === "Escape") reset();
            }}
          />
          <Button
            variant="primary"
            className="!bg-danger hover:!bg-danger/90"
            disabled={!confirmMatches}
            onClick={doDelete}
          >
            <Trash2 size={14} /> Delete
          </Button>
          <Button variant="ghost" onClick={reset}>
            Cancel
          </Button>
        </div>
      </div>
    );
  }

  // idle: the two action buttons
  return (
    <div className="flex items-center gap-1">
      <IconButton title="Rename group" onClick={() => { setRenameVal(name); setMode("rename"); }}>
        <Pencil size={14} />
      </IconButton>
      <IconButton title="Delete group (and all its contents)" onClick={() => { setConfirmVal(""); setMode("delete"); }}>
        <Trash2 size={14} className="text-danger" />
      </IconButton>
    </div>
  );
}
