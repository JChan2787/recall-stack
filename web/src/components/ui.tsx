"use client";
/**
 * Small set of on-theme UI primitives — simple cards, buttons, switches, badges.
 * (User's brief: "Simple looking cards and buttons. Minimalist. Purple accents on
 * a dark background.") Radix is used for the interactive bits that need a11y/state
 * (Switch); the rest are thin styled wrappers over native elements.
 */
import * as RSwitch from "@radix-ui/react-switch";
import * as RSlider from "@radix-ui/react-slider";
import { cn } from "@/lib/utils";
import type { ButtonHTMLAttributes, ReactNode, TextareaHTMLAttributes, InputHTMLAttributes, SelectHTMLAttributes } from "react";

export function Card({ className, children }: { className?: string; children: ReactNode }) {
  return (
    <div
      className={cn(
        "rounded-xl border bg-surface p-4 shadow-sm transition-colors",
        className,
      )}
    >
      {children}
    </div>
  );
}

type Variant = "primary" | "ghost" | "danger" | "outline";
const variants: Record<Variant, string> = {
  primary: "bg-accent text-white hover:bg-accent-soft",
  ghost: "bg-transparent text-fg-muted hover:bg-surface-2 hover:text-fg",
  danger: "bg-transparent text-danger hover:bg-danger/10",
  outline: "border bg-transparent text-fg hover:bg-surface-2",
};

export function Button({
  variant = "outline",
  className,
  children,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  return (
    <button
      className={cn(
        "inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50",
        variants[variant],
        className,
      )}
      {...props}
    >
      {children}
    </button>
  );
}

export function IconButton({
  className,
  children,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      className={cn(
        "inline-flex h-8 w-8 items-center justify-center rounded-lg text-fg-muted transition-colors hover:bg-surface-2 hover:text-fg disabled:opacity-40",
        className,
      )}
      {...props}
    >
      {children}
    </button>
  );
}

export function Switch({
  checked,
  onCheckedChange,
  disabled,
}: {
  checked: boolean;
  onCheckedChange: (v: boolean) => void;
  disabled?: boolean;
}) {
  return (
    <RSwitch.Root
      checked={checked}
      onCheckedChange={onCheckedChange}
      disabled={disabled}
      className={cn(
        "relative h-5 w-9 shrink-0 rounded-full border transition-colors",
        checked ? "bg-accent border-accent" : "bg-surface-2",
        disabled && "opacity-40",
      )}
    >
      <RSwitch.Thumb
        className={cn(
          "block h-3.5 w-3.5 translate-x-0.5 rounded-full bg-white transition-transform",
          "data-[state=checked]:translate-x-[18px]",
        )}
      />
    </RSwitch.Root>
  );
}

export function Slider({
  value,
  onValueChange,
  onCommit,
  disabled,
  // Defaults are the 0–1 float range the original callers assume; the gate
  // drawer's integer window slider passes min=1 max=50 step=1.
  min = 0,
  max = 1,
  step = 0.01,
}: {
  value: number;
  onValueChange: (v: number) => void;
  onCommit?: (v: number) => void;
  disabled?: boolean;
  min?: number;
  max?: number;
  step?: number;
}) {
  return (
    <RSlider.Root
      value={[value]}
      min={min}
      max={max}
      step={step}
      disabled={disabled}
      onValueChange={(v) => onValueChange(v[0])}
      onValueCommit={(v) => onCommit?.(v[0])}
      className="relative flex h-5 w-full touch-none select-none items-center"
    >
      {/* Thin (4px) pill track; unfilled side is a pale tint of the accent
          (a lighter shade of the same purple, on both themes), filled side is
          the solid accent — matching the reference. */}
      <RSlider.Track className="relative h-1 w-full grow rounded-full bg-accent/20">
        <RSlider.Range className="absolute h-full rounded-full bg-accent" />
      </RSlider.Track>
      {/* Donut thumb: thick accent ring, hollow white center (the reference's
          signature). White center reads on dark and light alike. */}
      <RSlider.Thumb className="block h-4 w-4 rounded-full border-[3px] !border-accent bg-white shadow transition-transform hover:scale-110 focus:outline-none focus:ring-2 focus:ring-accent/40" />
    </RSlider.Root>
  );
}

type BadgeTone = "neutral" | "accent" | "warn" | "ok" | "danger";
const tones: Record<BadgeTone, string> = {
  neutral: "bg-surface-2 text-fg-muted",
  accent: "bg-accent-faint text-accent",
  warn: "bg-warn/15 text-warn",
  ok: "bg-ok/15 text-ok",
  danger: "bg-danger/15 text-danger",
};

export function Badge({
  tone = "neutral",
  className,
  title,
  children,
}: {
  tone?: BadgeTone;
  className?: string;
  title?: string;
  children: ReactNode;
}) {
  return (
    <span
      title={title}
      className={cn(
        "inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-xs font-medium",
        tones[tone],
        className,
      )}
    >
      {children}
    </span>
  );
}

export function Input({ className, ...props }: InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={cn(
        "w-full rounded-lg border bg-bg px-2.5 py-1.5 text-sm text-fg outline-none transition-colors placeholder:text-fg-muted focus:border-accent",
        className,
      )}
      {...props}
    />
  );
}

export function Textarea({ className, ...props }: TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return (
    <textarea
      className={cn(
        "w-full rounded-lg border bg-bg px-2.5 py-1.5 text-sm text-fg outline-none transition-colors placeholder:text-fg-muted focus:border-accent",
        className,
      )}
      {...props}
    />
  );
}

export function Select({ className, children, ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className={cn(
        "rounded-lg border bg-bg px-2.5 py-1.5 text-sm text-fg outline-none transition-colors focus:border-accent",
        className,
      )}
      {...props}
    >
      {children}
    </select>
  );
}
