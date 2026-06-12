# Recall Stack — web dashboard

Next.js front-end for the Recall Stack backend (`127.0.0.1:5560`). Serves on port
**5561**, bound `0.0.0.0` (deliberate — LAN access for curation; see the root
README's security section before exposing it).

Five tabs:

- **Memories** — browse/edit/move/delete per scope; Gate + Floor drawers
  (per-memory `gate_on` / `relevance_floor`; value-presence is the opt-in,
  `0` clears); scope create/rename/toggle; unreadable-scope warning badges.
- **Codex** — entries, indexes, selective activation, toggles.
- **Controls** — every runtime knob (threshold, floors, top-k, gate, salience,
  reranker, input guard, chunker) plus the Threshold Probe and rerank
  score-board. All controls write through to `config.toml` and rehydrate from it
  on load — a session-only control is a bug.
- **Preview** — user-turn recall preview (the assembled recall block + message).
- **Connection** — embed endpoint config + model migration (re-embed), plus the
  optional reranker wiring.

## Run

```
npm install
npm run dev      # dev server on 5561
npm run build    # run before committing web/ changes
npm run start    # production serve on 5561 (serve the rebuild after shipping)
```

The backend URL defaults to `http://127.0.0.1:5560`; override with
`NEXT_PUBLIC_RECALL_URL`.

Stack: Next.js 16 / React 19, Zustand store ([src/lib/store.ts](src/lib/store.ts)),
Zod response schemas ([src/lib/schemas.ts](src/lib/schemas.ts)) — keep the schemas
in the SAME pass as any backend config/API change; they are the wire-boundary
validation layer — Radix primitives + Tailwind 4
([src/components/ui.tsx](src/components/ui.tsx)). No test runner; `next build` is
the gate.
