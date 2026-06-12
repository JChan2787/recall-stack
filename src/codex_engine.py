"""
codex_engine.py — lexical keyword matcher for the Codex.

Adapted from SpindL `codex/activation.py` (the standalone parts:
`parse_regex` + `match_keyword`). These are pure functions with NO dependency on
SillyTavern's CharacterBookEntry, timed effects, or selective-key logic — exactly
the clean core, nothing more.

DORMANT IN PHASE 2. The Phase-2 recall path reaches Codex entries ONLY by the
deterministic metadata pointer-follow (a recalled memory's `codex_refs`), never by
keyword. This matcher is the engine for the **Phase-3 lexical sweep** — the
secondary, default-OFF "weak bonus" path that scans the raw user message against
Codex `keywords`. It is shipped now (it's on the Phase-2 checklist) but
not wired until Phase 3.

ALSO PORTED (the Codex-parity audit's one approved feature):
  - secondary keys + selective AND/NOT logic (`evaluate_selective` below). Stateless,
    high-value precision: lets a one-token primary like "mini" require a co-occurrence
    ("conda") before firing. Reads `selective_logic` off the entry's OWN field, not
    SpindL's `extensions` bag (cleaner — we own the schema).

NOT lifted (still deferred / out of scope — a justified deviation):
  - timed effects (sticky / cooldown / delay) — no session turn-counter (open question);
    salience-decay covers what cooldown covered, and better.
  - priority / insertion_order ordering — no token budget, no trimming (we ship all).
  - the CharacterBookEntry-coupled activate_entry/activate_entries orchestration.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .codex_store import CodexEntry


def parse_regex(keyword: str) -> tuple[re.Pattern[str], bool] | None:
    """
    Parse a keyword as regex if it matches /pattern/ or /pattern/flags format.

    Returns (compiled pattern, True) or None if not a regex / invalid.
    Adapted from SpindL.
    """
    if not keyword.startswith("/"):
        return None

    last_slash = keyword.rfind("/")
    if last_slash <= 0:
        return None

    pattern = keyword[1:last_slash]
    flags_str = keyword[last_slash + 1 :]

    flags = 0
    for char in flags_str:
        if char == "i":
            flags |= re.IGNORECASE
        elif char == "m":
            flags |= re.MULTILINE
        elif char == "s":
            flags |= re.DOTALL
        # unknown flags ignored

    try:
        return (re.compile(pattern, flags), True)
    except re.error:
        return None


def match_keyword(
    text: str,
    keyword: str,
    case_sensitive: bool = False,
    match_whole_words: bool = False,
) -> bool:
    """
    Check if a keyword matches in the given text.

    Precedence: regex (/pattern/) → whole-word → substring.
    Adapted from SpindL.
    """
    if not keyword:
        return False

    regex_result = parse_regex(keyword)
    if regex_result is not None:
        pattern, _ = regex_result
        return bool(pattern.search(text))

    search_text = text if case_sensitive else text.lower()
    search_keyword = keyword if case_sensitive else keyword.lower()

    if match_whole_words:
        escaped = re.escape(search_keyword)
        pattern = rf"(?:^|\W)({escaped})(?:$|\W)"
        return bool(re.search(pattern, search_text))

    return search_keyword in search_text


def evaluate_selective(
    text: str,
    entry: "CodexEntry",
    primary_matched: bool,
    match_whole_words: bool = False,
) -> bool:
    """
    Apply the entry's selective (secondary-key) logic to a primary keyword hit
    (ported from SpindL `check_secondary_keys`).

    Returns the FINAL activation decision:
      - If the entry is not `selective`, or has no `secondary_keys`: the primary
        result stands unchanged (today's behavior — this function is a no-op pass-
        through for every non-selective entry).
      - Otherwise primary MUST have matched, AND the secondary keys must satisfy
        `selective_logic`:
          AND_ANY  → any secondary matches
          AND_ALL  → all secondaries match
          NOT_ANY  → NO secondary matches      (exclude-if-any-present)
          NOT_ALL  → not ALL secondaries match
        An unrecognized logic value falls back to AND_ANY (SpindL parity).

    `text` is the raw user message; `match_whole_words` threads through to each
    secondary `match_keyword` call (so a selective entry honors whole-word mode
    on its secondaries too).
    """
    if not entry.selective or not entry.secondary_keys:
        return primary_matched

    # Primary is a precondition for any secondary logic to apply.
    if not primary_matched:
        return False

    secondary_matches = [
        match_keyword(text, key, match_whole_words=match_whole_words)
        for key in entry.secondary_keys
    ]

    logic = entry.selective_logic
    if logic == "AND_ALL":
        return all(secondary_matches)
    if logic == "NOT_ANY":
        return not any(secondary_matches)
    if logic == "NOT_ALL":
        return not all(secondary_matches)
    # AND_ANY (default + fallback for any unknown value)
    return any(secondary_matches)
