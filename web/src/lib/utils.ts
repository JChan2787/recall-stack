import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

/** Merge Tailwind class strings, dedup-aware. */
export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/**
 * Validate a scope name client-side, mirroring the backend's Chroma rule
 * (MemoryStore._validate_scope_name): 3–512 chars, start/end alphanumeric, only
 * [a-zA-Z0-9._-] between, no '..'. Returns null if valid, else a short reason.
 * The backend is still authoritative (returns 400/ok:false) — this just catches
 * obvious misses (e.g. spaces) before a round-trip and shows inline guidance.
 */
export function scopeNameError(name: string): string | null {
  if (name.length < 3 || name.length > 512) return "3–512 characters";
  if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]*[a-zA-Z0-9]$/.test(name))
    return "letters, digits, . _ - only; start/end alphanumeric";
  if (name.includes("..")) return "no '..'";
  return null;
}
