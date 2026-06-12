"use client";
import { useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";
import { IconButton } from "./ui";

/**
 * Day/night toggle. Dark is the default; flipping to light adds `.light` to <html>
 * (globals.css swaps the CSS variables) and persists the choice in a COOKIE so the
 * server renders the correct theme on the first byte — no flash, no hydration
 * mismatch (see layout.tsx). The cookie is the source of truth; the toggle also
 * flips the class live so the change is instant without a reload.
 */
export function ThemeToggle() {
  const [light, setLight] = useState(false);

  useEffect(() => {
    // The server already set the class from the cookie; mirror it into state so
    // the icon matches without re-reading the cookie here.
    setLight(document.documentElement.classList.contains("light"));
  }, []);

  function toggle() {
    const next = !light;
    setLight(next);
    document.documentElement.classList.toggle("light", next);
    // 1-year cookie, root path, Lax — read server-side in layout.tsx.
    document.cookie = `recall-theme=${next ? "light" : "dark"}; path=/; max-age=31536000; SameSite=Lax`;
  }

  return (
    <IconButton onClick={toggle} title={light ? "Switch to dark" : "Switch to light"}>
      {light ? <Moon size={16} /> : <Sun size={16} />}
    </IconButton>
  );
}
