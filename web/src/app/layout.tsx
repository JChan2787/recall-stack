import type { Metadata } from "next";
import { cookies } from "next/headers";
import "./globals.css";

export const metadata: Metadata = {
  title: "Recall Stack",
  description: "Browse, edit, and tune the recall memory + Codex.",
};

/**
 * Server reads the theme cookie and renders the correct `className` on <html>
 * directly. Server and client agree on the first byte, so there is NO hydration
 * mismatch and NO dark→light flash — no pre-paint script needed. Dark is the
 * default when the cookie is absent. The ThemeToggle writes the cookie.
 */
export default async function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  const theme = (await cookies()).get("recall-theme")?.value === "light" ? "light" : "";
  return (
    <html lang="en" className={theme}>
      <body>{children}</body>
    </html>
  );
}
