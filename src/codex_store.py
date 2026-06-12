"""
codex_store.py — the Codex store for recall-stack (Phase 2: memory-anchored Codex).

A Codex entry holds a PRECISE payload (a code block, an exact identifier, a
`read <path>.md` pointer) — the kind of content semantic search retrieves
*poorly* (semantic dilution: embeddings capture aboutness, not literal strings).
So Codex entries are NOT embedded. They are reached deterministically by a
POINTER FOLLOW: a prose "anchor memory" (which a user's casual phrasing *can*
reach semantically) carries `codex_refs = [entry_id, ...]` in its metadata; recall
follows those IDs to the entries here. Fuzzy query → prose anchor (semantic) →
exact payload (lexical, by ID). No keyword-coincidence required.

This deliberately DEPARTS from SpindL's SillyTavern-style Codex (a justified,
scoped deviation, not drift):
  - SpindL keys/merges by character + global, with volumes. recall-stack has one
    flat store keyed by stable string ID, grouped by `index` (the "level").
  - SpindL's primary trigger is keyword matching (`activate_entries`). Ours is
    the metadata pointer-follow; keyword matching is the DEFERRED Phase-3 lexical
    sweep (default OFF), so the matcher lives dormant in codex_engine.py and is
    NOT consulted by the Phase-2 recall path.
  - SpindL timed effects (sticky / cooldown / delay / priority / insertion_order)
    are DEFERRED for v1 (open question) — a Claude Code session has no per-conversation
    turn counter the service can rely on. Keyword + enable-flag covers ~90%.

Two GATES, both enforced at fire-time (the SpindL landmine: a UI toggle that is
only *stored* and not *checked in the recall path* is a lie — storage tiers do
not imply retrieval filtering):
  - Gate 2a: the entry's own `enabled` flag.
  - Gate 2b: the entry's INDEX `enabled` flag.
(Gate 1 — "the recalled chunk references this entry" — lives in recall.py; it is
the pointer itself.)

Persistence mirrors SpindL's load/save-global-codex JSON pattern, simplified:
one `codex/codex.json` holding {entries, indexes}. The store HOT-RELOADS from
disk on every read (as SpindL reloads before each activation) so Phase-4 UI edits
take effect without a service restart.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


def _validate_index_name(name: str) -> None:
    """
    Validate a Codex index name. Same rule as memory scope names
    (MemoryStore._validate_scope_name) for a CONSISTENT UI, even though a Codex
    index is a JSON key (not a Chroma collection) so it isn't strictly bound by
    Chroma's rules: 3–512 chars, start/end alphanumeric, only [a-zA-Z0-9._-]
    between, no '..'. Raise ValueError on violation so the API surfaces a clean
    message instead of writing a junk key into codex.json.
    """
    if not (3 <= len(name) <= 512):
        raise ValueError("index name must be 3–512 characters")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*[a-zA-Z0-9]", name):
        raise ValueError(
            "index name must start/end alphanumeric and contain only "
            "letters, digits, '.', '_', '-'"
        )
    if ".." in name:
        raise ValueError("index name must not contain '..'")


VALID_SELECTIVE_LOGIC = ("AND_ANY", "AND_ALL", "NOT_ANY", "NOT_ALL")


@dataclass
class CodexEntry:
    """
    One Codex entry — a precise payload reachable by ID.

    Fields:
        id: stable string ID (e.g. "codex_example_hashmap"). The pointer target.
        content: the precise payload (code block / command / `read <path>.md`).
        index: the group this entry belongs to (the "level"). Its own enable
            flag (Gate 2b) lives on the index, not here.
        enabled: per-entry toggle (Gate 2a). Enforced at fire-time.
        keywords: PRIMARY activation keywords for the lexical sweep. The Phase-2
            pointer-follow never reads these. Empty is fine (the sweep skips the
            entry entirely — a pure pointer-follow entry needs none).
        selective: when True, the sweep also evaluates `secondary_keys` against the
            message under `selective_logic` BEFORE accepting a primary hit. When
            False (default), behaves exactly as before — primary match is the whole
            test. (Ported from SpindL's Codex — the AND/NOT precision
            gate that lets a one-token keyword like "mini" require a co-occurrence
            before firing, instead of activating on every casual mention.)
        secondary_keys: the keys evaluated under `selective_logic`. Ignored unless
            `selective` is True and the list is non-empty.
        selective_logic: one of AND_ANY / AND_ALL / NOT_ANY / NOT_ALL.
            - AND_ANY: primary AND (ANY secondary matches)
            - AND_ALL: primary AND (ALL secondaries match)
            - NOT_ANY: primary AND NOT (any secondary matches)  ← exclude-if-present
            - NOT_ALL: primary AND NOT (all secondaries match)
            An unknown value falls back to AND_ANY at evaluation time (SpindL parity).

    (Still deferred from SpindL, intentionally absent: sticky, cooldown, delay,
    priority, insertion_order, position — all turn-counter-bound or budget-bound,
    correctly out of scope; salience-decay covers what cooldown covered.)
    """

    id: str
    content: str
    index: str = "default"
    enabled: bool = True
    keywords: list[str] = field(default_factory=list)
    selective: bool = False
    secondary_keys: list[str] = field(default_factory=list)
    selective_logic: str = "AND_ANY"

    @classmethod
    def from_raw(cls, raw: dict) -> "CodexEntry":
        """
        Rebuild an entry from a codex.json record. Single source of field-mapping
        truth so the selective fields are read consistently at every
        load site, and older records lacking them default cleanly (backward-compat:
        an older entry simply reads selective=False → unchanged behavior).
        """
        return cls(
            id=raw["id"],
            content=raw["content"],
            index=raw.get("index", "default"),
            enabled=raw.get("enabled", True),
            keywords=raw.get("keywords", []),
            selective=raw.get("selective", False),
            secondary_keys=raw.get("secondary_keys", []),
            selective_logic=raw.get("selective_logic", "AND_ANY"),
        )


class CodexStore:
    """
    Flat, ID-keyed Codex store with per-entry + per-index enable gates.

    On-disk shape (`<codex_dir>/codex.json`):
        {
          "indexes": {"<index_name>": {"enabled": true}, ...},
          "entries": {"<entry_id>": {<CodexEntry fields>}, ...}
        }

    Hot-reloads from disk on every read so external (Phase-4 UI) edits land
    without a restart. Missing file = empty store (Phase 2 starts empty;
    initial entries are seeded in).
    """

    def __init__(self, codex_dir: str):
        self._dir = Path(codex_dir)
        self._path = self._dir / "codex.json"
        logger.info("Initializing CodexStore at %s", self._path)

    # ── disk I/O ──────────────────────────────────────────────────────

    def _load(self) -> dict:
        """Read codex.json from disk. Empty/missing → empty store. Always fresh."""
        if not self._path.exists():
            return {"indexes": {}, "entries": {}}
        try:
            with open(self._path, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.error("Failed to read codex store (%s): %s", self._path, e)
            return {"indexes": {}, "entries": {}}
        data.setdefault("indexes", {})
        data.setdefault("entries", {})
        return data

    def _save(self, data: dict) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    # ── gates (enforced at fire-time, see recall.py) ──────────────────

    def get_enabled_entry(self, entry_id: str) -> CodexEntry | None:
        """
        Return the entry IFF it passes BOTH gates (entry enabled AND its index
        enabled). Returns None when the entry is missing OR either gate is off —
        a disabled entry/index suppresses the payload while the prose anchor
        still ships. Re-reads disk so UI toggles are honored live.
        """
        data = self._load()
        raw = data["entries"].get(entry_id)
        if raw is None:
            logger.debug("codex_ref points at unknown entry '%s'", entry_id)
            return None

        entry = CodexEntry.from_raw(raw)

        if not entry.enabled:  # Gate 2a
            logger.debug("codex entry '%s' disabled (Gate 2a)", entry_id)
            return None

        index_meta = data["indexes"].get(entry.index, {"enabled": True})
        if not index_meta.get("enabled", True):  # Gate 2b
            logger.debug(
                "codex entry '%s' suppressed: index '%s' disabled (Gate 2b)",
                entry_id,
                entry.index,
            )
            return None

        return entry

    # ── CRUD (Phase-2 seeding; full surface lands in the Phase-4 UI) ──

    def add(self, entry: CodexEntry) -> str:
        """Upsert an entry by ID; auto-registers its index (enabled) if new."""
        data = self._load()
        data["entries"][entry.id] = asdict(entry)
        data["indexes"].setdefault(entry.index, {"enabled": True})
        self._save(data)
        return entry.id

    def get(self, entry_id: str) -> CodexEntry | None:
        """Raw fetch ignoring gates (for inspection / Phase-4 UI)."""
        raw = self._load()["entries"].get(entry_id)
        if raw is None:
            return None
        return CodexEntry.from_raw(raw)

    def set_entry_enabled(self, entry_id: str, enabled: bool) -> bool:
        data = self._load()
        if entry_id not in data["entries"]:
            return False
        data["entries"][entry_id]["enabled"] = enabled
        self._save(data)
        return True

    def set_index_enabled(self, index: str, enabled: bool) -> bool:
        data = self._load()
        data["indexes"].setdefault(index, {"enabled": True})["enabled"] = enabled
        self._save(data)
        return True

    def create_index(self, index: str) -> bool:
        """
        Create an empty index (the Phase-4 UI "+ new index" — pre-create a Codex
        grouping before adding entries, mirroring memory scope creation). An empty
        index is a supported, persisted state (see delete()/set_index rationale:
        "an empty index is harmless"). Returns True if newly created, False if it
        already existed. Raises ValueError on an invalid name (same rule as memory
        scopes, for a consistent UI), so the API can surface a clean message.
        """
        _validate_index_name(index)
        data = self._load()
        if index in data["indexes"]:
            return False
        data["indexes"][index] = {"enabled": True}
        self._save(data)
        return True

    def delete_index(self, index: str) -> int | None:
        """
        Delete an index AND every entry filed under it (the `rm -rf`). Returns the
        number of child entries removed (0 for an empty index) on success, or None
        if the index didn't exist (idempotent no-op, not an error).

        Unlike a memory-scope delete (Chroma drops vectors), this is a JSON rewrite:
        drop the index key + every entry whose `index == name`. A deleted child may
        leave a memory's `codex_refs` dangling — recall already degrades a dead
        pointer to no-op (get_enabled_entry → None), so a bulk delete can't break
        recall (same guarantee as the single-entry delete()). The UI gates this with
        type-to-confirm; the backend is a clean primitive.
        """
        data = self._load()
        if index not in data["indexes"]:
            return None
        victims = [eid for eid, e in data["entries"].items() if e.get("index", "default") == index]
        for eid in victims:
            del data["entries"][eid]
        del data["indexes"][index]
        self._save(data)
        return len(victims)

    def rename_index(self, old: str, new: str) -> bool:
        """
        Rename an index and re-file every child entry's `index` field onto the new
        name. A pure relabel (NOT a merge):

          - `new` is validated (same rule as create); invalid → ValueError.
          - REJECT on collision: if `new` already exists, raise ValueError. Rename
            never silently merges two indexes (deliberate design decision).
          - `old` absent → return False.
          - old == new → no-op True.

        The index's enabled state carries over to the new key (so a gated-off index
        stays gated-off after rename).
        """
        if old == new:
            return True
        _validate_index_name(new)
        data = self._load()
        if old not in data["indexes"]:
            return False
        if new in data["indexes"]:
            raise ValueError(f"index '{new}' already exists — rename would merge; rejected")
        # Carry the enabled state to the new key; re-file every child entry.
        data["indexes"][new] = data["indexes"].pop(old)
        for e in data["entries"].values():
            if e.get("index", "default") == old:
                e["index"] = new
        self._save(data)
        return True

    def delete(self, entry_id: str) -> bool:
        """
        Delete a Codex entry. Returns True if it existed. Does NOT delete the
        entry's index even if it becomes empty (an empty index is harmless and
        the user may re-add to it); index cleanup is a separate explicit action.
        Leaves any memory's `codex_refs` pointing here DANGLING — recall already
        degrades a dead pointer to no-op (get_enabled_entry → None), so a delete
        can't break recall. The Phase-4 UI surfaces dangling refs as a warning.
        """
        data = self._load()
        if entry_id not in data["entries"]:
            return False
        del data["entries"][entry_id]
        self._save(data)
        return True

    def update_content(self, entry_id: str, content: str) -> bool:
        """Edit an entry's payload in place (ID stable). False if absent."""
        data = self._load()
        if entry_id not in data["entries"]:
            return False
        data["entries"][entry_id]["content"] = content
        self._save(data)
        return True

    def update_keywords(self, entry_id: str, keywords: list[str]) -> bool:
        """Replace an entry's PRIMARY lexical-sweep keywords. False if absent."""
        data = self._load()
        if entry_id not in data["entries"]:
            return False
        data["entries"][entry_id]["keywords"] = list(keywords)
        self._save(data)
        return True

    def set_selective(
        self,
        entry_id: str,
        *,
        selective: bool,
        secondary_keys: list[str],
        selective_logic: str,
    ) -> bool:
        """
        Configure an entry's selective (secondary-key) logic for the lexical sweep.
        Writes all three fields atomically. False if the entry is absent.
        Raises ValueError on an unknown logic operator so the API surfaces a clean
        message rather than persisting a value the matcher will silently fall back
        on. selective=False is allowed with any secondary_keys/logic (they just
        sit dormant until selective is flipped on).
        """
        if selective_logic not in VALID_SELECTIVE_LOGIC:
            raise ValueError(
                f"selective_logic must be one of {VALID_SELECTIVE_LOGIC}"
            )
        data = self._load()
        if entry_id not in data["entries"]:
            return False
        rec = data["entries"][entry_id]
        rec["selective"] = bool(selective)
        rec["secondary_keys"] = list(secondary_keys)
        rec["selective_logic"] = selective_logic
        self._save(data)
        return True

    def set_index(self, entry_id: str, index: str) -> bool:
        """
        Move an entry to a different index (auto-registers the index enabled if
        new). False if the entry is absent. The old index is left in place even
        if now empty (see delete()'s rationale).
        """
        data = self._load()
        if entry_id not in data["entries"]:
            return False
        data["entries"][entry_id]["index"] = index
        data["indexes"].setdefault(index, {"enabled": True})
        self._save(data)
        return True

    def inbound_ref_counts(self, ref_counts: dict[str, int]) -> list[dict]:
        """
        Annotate every entry with how many memories anchor it (inbound
        `codex_refs`), for the Phase-4 curation warning. The caller supplies the
        tally (it lives in the memory store, not here); this just joins it onto
        the entry list. An entry with 0 inbound refs is unreachable via the
        primary pointer-follow path — surfaced as a warning in the UI.
        """
        return [
            {
                "id": e.id,
                "index": e.index,
                "enabled": e.enabled,
                "keywords": e.keywords,
                "content": e.content,
                "selective": e.selective,
                "secondary_keys": e.secondary_keys,
                "selective_logic": e.selective_logic,
                "inbound_refs": ref_counts.get(e.id, 0),
            }
            for e in self.all_entries()
        ]

    def all_entries(self) -> list[CodexEntry]:
        data = self._load()
        return [CodexEntry.from_raw(r) for r in data["entries"].values()]

    def indexes(self) -> dict[str, dict]:
        return self._load()["indexes"]
