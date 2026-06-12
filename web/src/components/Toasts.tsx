"use client";
import { CheckCircle2, XCircle, X } from "lucide-react";
import { useStore } from "@/lib/store";
import { cn } from "@/lib/utils";

/** Bottom-right toast stack — mutation results + errors from store.run/toast. */
export function Toasts() {
  const toasts = useStore((s) => s.toasts);
  const dismiss = useStore((s) => s.dismissToast);

  return (
    <div className="pointer-events-none fixed bottom-4 right-4 z-50 flex w-80 flex-col gap-2">
      {toasts.map((t) => (
        <div
          key={t.id}
          className={cn(
            "pointer-events-auto flex items-start gap-2 rounded-lg border bg-surface px-3 py-2 text-sm shadow-lg",
            t.kind === "error" ? "border-danger/40" : "border-ok/40",
          )}
        >
          {t.kind === "error" ? (
            <XCircle size={16} className="mt-0.5 shrink-0 text-danger" />
          ) : (
            <CheckCircle2 size={16} className="mt-0.5 shrink-0 text-ok" />
          )}
          <span className="flex-1 break-words text-fg">{t.msg}</span>
          <button onClick={() => dismiss(t.id)} className="shrink-0 text-fg-muted hover:text-fg">
            <X size={14} />
          </button>
        </div>
      ))}
    </div>
  );
}
