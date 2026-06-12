"""
user_prompt_submit.py — the thin UserPromptSubmit hook client for recall-stack.

Contract:
    stdin  : the Claude Code UserPromptSubmit payload (JSON), containing `prompt`.
    action : THREE-WAY ROUTE on the prompt:
               1. /force-activate-mem|codex …  → POST /force (arm; inject nothing)
               2. any other /command           → SKIP (inject nothing, no recall)
               3. normal typed message         → POST /recall, print additionalContext
    stdout : the returned additionalContext (normal path only). Empty → nothing.
    exit   : ALWAYS 0.

The skip-guard (route 2) rests on a MEASURED fact: the hook receives the
LITERAL `/command` text in `prompt`, NOT the expanded skill prose. So a
prompt starting with "/" IS a command/skill invocation by definition — detection
is a one-line prefix check, no command list to maintain, can't go stale (a new
command still starts with "/"). Design intent: commands and manually invoked
skills must not trigger a ChromaDB or Codex query.

GRACEFUL DEGRADE IS THE LAW: any failure — service down,
timeout, malformed payload, bad response, a malformed /force command — prints
NOTHING and exits 0. A slow/dead service or a botched force must NEVER break the
turn. The routing brain inherits this: a force parse error degrades to "arm
nothing" (NOT a crash, NOT accidental recall on a command turn).
"""

import json
import shlex
import sys
import urllib.request

# Force UTF-8 stdout regardless of the Windows console codepage. Without this,
# Python on Windows encodes stdout as cp1252 — an em-dash (—) becomes the lone
# byte 0x97, which is INVALID UTF-8. The harness reads hook output as UTF-8, so
# that byte would land in the assistant's context as the replacement char (a
# corrupted memory block — exactly the silent degradation this hook must avoid).
try:
    sys.stdout.reconfigure(encoding="utf-8")  # Python 3.7+
except Exception:
    pass

# The recall service. Loopback only — never bind beyond localhost. Port 5560 = recall-stack
# (5559 is the embed server).
BASE_URL = "http://127.0.0.1:5560"
RECALL_URL = BASE_URL + "/recall"
FORCE_URL = BASE_URL + "/force"

# Client-side request cap. Kept BELOW the harness per-hook timeout so this client
# fails on its own terms (clean empty) before the harness reaps it mid-flight.
REQUEST_TIMEOUT = 10.0

# Force command prefixes (the only commands the hook acts ON rather than skips).
FORCE_MEM_CMD = "/force-activate-mem"
FORCE_CODEX_CMD = "/force-activate-codex"


def _emit_nothing() -> None:
    """Degrade path: print nothing, exit clean. The turn proceeds memory-blind."""
    sys.exit(0)


def _post(url: str, payload: dict) -> dict | None:
    """POST JSON, return the decoded dict, or None on ANY failure (degrade)."""
    try:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _route_force(prompt: str) -> None:
    """
    Route a /force-x command: arm the target via /force, inject NOTHING this turn.
    The forced content ships on the NEXT normal recall. A parse/POST failure
    degrades to arm-nothing — never a crash, never accidental recall on this turn.
    """
    stripped = prompt.strip()
    try:
        # shlex handles the quoted prose arg: /force-activate-mem "some thing"
        tokens = shlex.split(stripped)
    except Exception:
        tokens = stripped.split()

    if not tokens:
        _emit_nothing()
        return

    cmd = tokens[0].lower()
    if cmd == FORCE_MEM_CMD:
        query = " ".join(tokens[1:]).strip()
        if query:
            _post(FORCE_URL, {"kind": "mem", "query": query})
        # else: nothing to force; silently arm nothing.
    elif cmd == FORCE_CODEX_CMD:
        # Remaining tokens are Codex entry IDs (comma- or space-separated).
        rest = " ".join(tokens[1:]).replace(",", " ").split()
        if rest:
            _post(FORCE_URL, {"kind": "codex", "codex_ids": rest})
    # Either way: the command turn injects nothing.
    _emit_nothing()


def main() -> None:
    # 1. Read the hook payload from stdin. Any parse failure → degrade.
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except Exception:
        _emit_nothing()
        return

    prompt = payload.get("prompt", "")
    if not isinstance(prompt, str) or not prompt.strip():
        _emit_nothing()
        return

    stripped = prompt.lstrip()

    # ── THE THREE-WAY ROUTE ───────────────────────────────────────────────
    # 1. /force-x → arm, inject nothing.
    low = stripped.lower()
    if low.startswith(FORCE_MEM_CMD) or low.startswith(FORCE_CODEX_CMD):
        _route_force(stripped)
        return

    # 2. Any other slash command / skill → SKIP (the measured skip-guard: the
    #    hook sees the literal "/cmd", so a leading "/" IS a command). No recall,
    #    no query — by design, commands don't trigger recall.
    if stripped.startswith("/"):
        _emit_nothing()
        return

    # 3. Normal typed message → recall. Any failure → degrade.
    data = _post(RECALL_URL, {"prompt": prompt})
    if data is None:
        _emit_nothing()
        return
    ctx = data.get("additionalContext", "")
    if ctx:
        sys.stdout.write(ctx)
    sys.exit(0)


if __name__ == "__main__":
    main()
