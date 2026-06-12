/**
 * Zustand store — the single source of truth the UI renders from.
 *
 * Mirrors the recall-stack service: health, scopes, the memories of the selected
 * scope, the Codex data, live salience, and the last-recall preview. Actions call
 * the typed api client and refresh the relevant slice. Mutations are followed by a
 * reload of what they touched (the service is authoritative — we don't optimistically
 * guess its post-mutation state, especially with re-keying edits and re-embedding moves).
 *
 * Lesson (landmine adapted from SpindL): call the selector directly — do NOT spread a
 * selector return into useStore() or it re-renders infinitely. Components select the
 * exact fields they need.
 */
import { create } from "zustand";
import { api } from "./api";
import type { CodexData, Health, LastRecall, Memory, SalienceData } from "./schemas";

type Status = "idle" | "loading" | "error";

interface Toast {
  id: number;
  kind: "ok" | "error";
  msg: string;
}

interface RecallStore {
  // connection
  health: Health | null;
  connStatus: Status;
  connError: string | null;

  // data
  scopes: Record<string, number>;
  scopesEnabled: Record<string, boolean>; // per-scope recall enable state
  scopesErrors: Record<string, string>; // listed-but-unreadable scopes ({name: error})
  selectedScope: string | null;
  memories: Memory[];
  memoriesStatus: Status;

  codex: CodexData | null;
  salience: SalienceData | null;
  lastRecall: LastRecall | null;

  // toasts
  toasts: Toast[];

  // actions
  refreshHealth: () => Promise<void>;
  refreshScopes: () => Promise<void>;
  selectScope: (scope: string) => Promise<void>;
  refreshMemories: () => Promise<void>;
  refreshCodex: () => Promise<void>;
  refreshSalience: () => Promise<void>;
  refreshLastRecall: () => Promise<void>;
  refreshAll: () => Promise<void>;

  // helpers exposed for mutating components
  toast: (kind: "ok" | "error", msg: string) => void;
  dismissToast: (id: number) => void;
  /** Run a mutation, toast its result, then refresh the given slices. */
  run: (label: string, fn: () => Promise<{ ok?: boolean; note?: string }>, after?: () => Promise<void>) => Promise<void>;
}

let toastSeq = 0;

export const useStore = create<RecallStore>((set, get) => ({
  health: null,
  connStatus: "idle",
  connError: null,

  scopes: {},
  scopesEnabled: {},
  scopesErrors: {},
  selectedScope: null,
  memories: [],
  memoriesStatus: "idle",

  codex: null,
  salience: null,
  lastRecall: null,

  toasts: [],

  refreshHealth: async () => {
    set({ connStatus: "loading", connError: null });
    try {
      const health = await api.health();
      set({ health, connStatus: "idle" });
    } catch (e) {
      set({ connStatus: "error", connError: (e as Error).message, health: null });
    }
  },

  refreshScopes: async () => {
    try {
      const { scopes, enabled, errors } = await api.scopes();
      set({ scopes, scopesEnabled: enabled ?? {}, scopesErrors: errors ?? {} });
      // default-select the first scope if none chosen and any exist
      const cur = get().selectedScope;
      const names = Object.keys(scopes);
      if (!cur && names.length) await get().selectScope(names[0]);
    } catch (e) {
      get().toast("error", `scopes: ${(e as Error).message}`);
    }
  },

  selectScope: async (scope) => {
    set({ selectedScope: scope });
    await get().refreshMemories();
  },

  refreshMemories: async () => {
    const scope = get().selectedScope;
    if (!scope) {
      set({ memories: [] });
      return;
    }
    set({ memoriesStatus: "loading" });
    try {
      const memories = await api.memories(scope);
      set({ memories, memoriesStatus: "idle" });
    } catch (e) {
      set({ memoriesStatus: "error" });
      get().toast("error", `memories: ${(e as Error).message}`);
    }
  },

  refreshCodex: async () => {
    try {
      set({ codex: await api.codex() });
    } catch (e) {
      get().toast("error", `codex: ${(e as Error).message}`);
    }
  },

  refreshSalience: async () => {
    try {
      set({ salience: await api.salience() });
    } catch (e) {
      get().toast("error", `salience: ${(e as Error).message}`);
    }
  },

  refreshLastRecall: async () => {
    try {
      set({ lastRecall: await api.lastRecall() });
    } catch (e) {
      get().toast("error", `last-recall: ${(e as Error).message}`);
    }
  },

  refreshAll: async () => {
    await get().refreshHealth();
    await Promise.all([
      get().refreshScopes(),
      get().refreshCodex(),
      get().refreshSalience(),
      get().refreshLastRecall(),
    ]);
  },

  toast: (kind, msg) => {
    const id = ++toastSeq;
    set((s) => ({ toasts: [...s.toasts, { id, kind, msg }] }));
    // auto-dismiss after 4s
    setTimeout(() => get().dismissToast(id), 4000);
  },

  dismissToast: (id) =>
    set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),

  run: async (label, fn, after) => {
    try {
      const res = await fn();
      const ok = res.ok !== false;
      get().toast(ok ? "ok" : "error", res.note ? `${label}: ${res.note}` : label);
      if (after) await after();
    } catch (e) {
      get().toast("error", `${label}: ${(e as Error).message}`);
    }
  },
}));
