"""Ingest the files-to-embed corpus into the running recall-stack service.

Reads _manifest.toml, seeds each [[memory]] via POST /seed (Chroma embeds at
write-time through the embed server) and each [[codex]] via POST /seed-codex.

Each .md is one atomic chunk under the 500-token cap (verified), so NO chunking
is needed — straight seed, atomic pass-through. This is the simple ingest
pipeline; a future version would carry title/report metadata once the API does.

Usage:  conda run -n recall-stack python scripts/ingest_corpus.py [--folder PATH] [--service URL] [--dry-run]

--folder defaults to corpus/seeds (relative to the repo root); point it at any
directory containing a _manifest.toml plus the .md files it references.
--service defaults to the standard hub address (http://127.0.0.1:5560).
"""
import argparse
import tomllib
from pathlib import Path

import requests

DEFAULT_SERVICE = "http://127.0.0.1:5560"
DEFAULT_FOLDER = Path(__file__).resolve().parent.parent / "corpus" / "seeds"

SERVICE = DEFAULT_SERVICE


def main() -> int:
    global SERVICE
    parser = argparse.ArgumentParser(
        description="Ingest a seed corpus into the running recall-stack service."
    )
    parser.add_argument(
        "--folder", type=Path, default=DEFAULT_FOLDER,
        help="corpus directory containing _manifest.toml (default: corpus/seeds "
             "under the repo root)",
    )
    parser.add_argument(
        "--service", default=DEFAULT_SERVICE,
        help="base URL of the running hub (default: %(default)s)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="print what would be seeded without POSTing anything",
    )
    args = parser.parse_args()
    folder: Path = args.folder
    dry: bool = args.dry_run
    SERVICE = args.service

    manifest = tomllib.loads((folder / "_manifest.toml").read_text(encoding="utf-8"))
    mems = manifest.get("memory", [])
    codex = manifest.get("codex", [])

    # Health gate — refuse to seed if the embed server isn't actually ready
    # (a not-ready embed server would store zero/garbage vectors silently).
    h = requests.get(f"{SERVICE}/health", timeout=5).json()
    if h.get("embed_server") != "ready":
        print(f"ABORT: embed server not ready — {h.get('embed_detail')}")
        return 1
    print(f"embed ready: {h['embed_model']} dim={h['embed_dim']}  "
          f"scopes(config)={h['scopes']}")
    print(f"{len(mems)} memories, {len(codex)} codex entries to ingest"
          f"{'  [DRY RUN]' if dry else ''}\n")

    # Codex FIRST so anchors resolve the moment their memories land.
    for c in codex:
        payload = {"id": c["id"], "index": c["index"], "content": c["content"],
                   "keywords": c.get("keywords", []),
                   "selective": c.get("selective", False),
                   "secondary_keys": c.get("secondary_keys", []),
                   "selective_logic": c.get("selective_logic", "AND_ANY")}
        if dry:
            print(f"  [codex] would seed {c['id']} -> index={c['index']}")
            continue
        r = requests.post(f"{SERVICE}/seed-codex", json=payload, timeout=30)
        r.raise_for_status()
        print(f"  [codex] {r.json()['id']} -> index={r.json()['index']}")

    ok, fail = 0, 0
    for m in mems:
        text = (folder / m["file"]).read_text(encoding="utf-8").strip()
        payload = {"scope": m["scope"], "content": text}
        if m.get("occurred"):
            payload["occurred"] = m["occurred"]
        if m.get("codex_refs"):
            payload["codex_refs"] = m["codex_refs"]
        if m.get("title"):
            payload["title"] = m["title"]
        if m.get("report"):
            payload["report"] = str(m["report"])
        if dry:
            print(f"  [mem] would seed {m['file']} -> {m['scope']}  "
                  f"({len(text)} chars)  title={m.get('title')!r} report={m.get('report')!r}")
            ok += 1
            continue
        r = requests.post(f"{SERVICE}/seed", json=payload, timeout=30)
        if r.status_code != 200:
            print(f"  [mem] FAIL {m['file']} -> {r.status_code} {r.text}")
            fail += 1
            continue
        body = r.json()
        # IDEMPOTENT META PATCH: /seed content-hash short-circuits on an existing
        # doc (returns the id WITHOUT touching metadata), so a re-ingest would not
        # update title/report/date on already-embedded memories. Always follow with
        # an in-place /memory/meta so re-running this script reconciles metadata.
        meta = {"scope": body["scope"], "id": body["id"]}
        meta["occurred"] = m.get("occurred", "")  # "" clears if removed from manifest
        meta["title"] = m.get("title", "")
        meta["report"] = str(m["report"]) if m.get("report") else ""
        if m.get("codex_refs"):
            meta["codex_refs"] = m["codex_refs"]
        mr = requests.post(f"{SERVICE}/memory/meta", json=meta, timeout=30)
        flag = "" if mr.ok and mr.json().get("ok") else f"  META-FAIL {mr.status_code}"
        print(f"  [mem] {m['file']} -> {body['scope']} (id {body['id'][:12]}){flag}")
        ok += 1

    print(f"\nDone. memories: {ok} ok, {fail} fail.")
    if not dry:
        s = requests.get(f"{SERVICE}/scopes", timeout=5).json()["scopes"]
        print(f"on-disk scopes now: {s}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
