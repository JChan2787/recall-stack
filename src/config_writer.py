"""
config_writer — surgical, comment-preserving writes of the embedding keys into
config.toml (the Connection tab's settings-persistence path).

WHY NOT reserialize the whole file:
    The design chose TOML partly because it's comment-friendly — the *why*
    lives next to each value (see config.toml.example). `tomllib` is READ-only
    (no dumper in the stdlib), and any third-party round-trip dumper would strip
    or reorder comments — the exact round-trip-serialization sin (the ruamel
    comment-mangling landmine) the project deliberately avoids. So this does NOT
    parse-and-reserialize.

WHAT IT DOES instead: a targeted per-line rewrite of ONLY the three embedding
keys (`embed_base_url`, `embed_model`, `embed_dim`). Every other line — comments,
spacing, unrelated keys — is preserved byte-for-byte. A key already present is
replaced in place (alignment-padding preserved by re-detecting it); a key absent
is appended under an "added by Connection tab" marker. A `.bak` copy
is written FIRST, so a botched write is always recoverable (config corruption is
unacceptable — back up before touching).

This is the ONLY place the service writes its own config file. An earlier design
note said the service treats config.toml as read-only; this reverses that
DELIBERATELY (so the GUI can persist settings) — scoped to these three keys,
backup-first.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

# The keys this writer is allowed to touch. Scoped tight on purpose — the writer
# never rewrites tuning/salience/bind keys, only the embedding endpoint identity.
_EMBED_KEYS = ("embed_base_url", "embed_model", "embed_dim")


class ConfigWriteError(Exception):
    """A config.toml write failed (unwritable path, etc.). Surfaced as ok:false."""


def _format_value(key: str, value) -> str:
    """TOML-render a value by Python type: bool→true/false, int/float bare, str quoted.

    Generalized from the embed-only writer: was special-cased on the key name
    (`embed_dim` → int); now keys off the value's runtime type so ANY config key — int
    steppers (top_k, max_input_tokens), float (relevance_threshold), bool (sweep) —
    renders correctly. TOML booleans are lowercase `true`/`false`; ints/floats are bare;
    everything else is a double-quoted, escaped string."""
    if isinstance(value, bool):  # MUST precede int — bool is a subclass of int
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    # strings (and anything else) — double-quote, escape embedded quotes/backslashes.
    s = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'


def _key_line_re(key: str) -> re.Pattern:
    """Match a top-level `key = ...` assignment line (optional leading spaces, an
    aligned '=' with surrounding whitespace). A commented `# key = ...` line is NOT
    matched (it stays a comment) — we only replace a LIVE assignment."""
    return re.compile(rf"^(\s*){re.escape(key)}(\s*)=(\s*).*$")


def write_keys(
    config_path: str,
    values: dict,
    *,
    marker: str = "# added by recall-stack (runtime setting persisted)",
    backup: bool = True,
) -> str:
    """
    Persist an arbitrary set of `key = value` pairs into config.toml, preserving every
    other line byte-for-byte (generalized from write_embed_keys so the Controls
    steppers can cache their values the same way the Connection tab caches the embed
    keys — a control that doesn't survive restart is a persistence bug).

    - When `backup=True` (default), backs up the existing file to `<config_path>.<n>.bak`
      FIRST (n = first free index). Backup-first earns its keep for DESTRUCTIVE writes
      (the Connection tab — a model swap re-embeds the whole corpus, hard to un-ring).
      Pass `backup=False` for LOW-RISK, high-frequency writes (the Controls steppers —
      clamped, bounded, trivially re-entered): backing those up just litters the config
      dir with churn (the writer originally made no backups; once GUI write-through
      multiplied writes ~10x, the .bak files piled up fast in a single session).
      Asymmetric protection matched to asymmetric risk.
    - Replaces each key's existing LIVE assignment line in place (alignment padding
      around '=' preserved); appends any key with no live assignment under `marker`.
      A commented `# key = ...` line is NOT matched — it stays a comment, and the live
      value is appended (so the documented default-comment is left intact).
    - If config_path does not exist yet, creates a minimal file with just these keys.

    `values` maps key→value; the value's Python type drives TOML rendering (bool/int/
    float/str — see _format_value). Returns the backup path ("" if no backup was taken,
    whether because `backup=False` or there was no prior file). Raises ConfigWriteError
    on any IO failure (and, when a backup exists, restores it on a failed write — never
    leaves a half-written config).

    Values are NOT range/type-validated here — the caller already clamped them, and
    load_config() re-validates on next boot. This writer's job is a faithful,
    recoverable write, not policy.
    """
    keys = tuple(values.keys())
    p = Path(config_path)

    # New file: the service was on env/defaults, no config.toml yet. Write a small one.
    if not p.exists():
        lines = [
            "# recall-stack configuration.",
            "# Precedence: RECALL_STACK_* env var > this file > built-in defaults.",
            "",
        ]
        for k in keys:
            lines.append(f"{k} = {_format_value(k, values[k])}")
        try:
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError as e:
            raise ConfigWriteError(f"could not create {config_path}: {e}") from e
        return ""

    # Read the current file once, up front — needed both for the no-op check below
    # and for the line-by-line rewrite further down.
    try:
        original = p.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigWriteError(f"could not read {config_path}: {e}") from e

    # NO-OP GUARD: if every target key already holds the exact value we'd
    # write, do NOTHING — no rewrite, no backup. The embed-config path (write_embed_keys)
    # fires on every /embed/config call including readiness re-validations where the
    # model/url/dim are unchanged; without this, each no-op call took a .bak (7 piled up
    # in one ingest session). A backup must mean "a real change happened," not "a write
    # endpoint was touched." This restores the protection-matched-to-risk rule: the
    # destructive Connection-tab swap still backs up (values genuinely differ); a no-op
    # re-validation writes nothing. The cheapest honest fix — don't write what's already true.
    if _all_values_present_and_equal(original, values):
        return ""

    # Existing file with a real change: optionally back it up first, then rewrite
    # line-by-line. The backup is skipped for low-risk stepper writes (backup=False) to
    # stop config-dir churn; kept for destructive Connection-tab writes (backup=True).
    backup_path = None
    if backup:
        backup_path = _next_backup_path(p)
        try:
            shutil.copy2(p, backup_path)
        except OSError as e:
            raise ConfigWriteError(f"could not back up {config_path}: {e}") from e

    # Preserve the file's line ending; splitlines(keepends) loses it on rewrite, so
    # detect it once and rejoin with it.
    newline = "\r\n" if "\r\n" in original else "\n"
    src_lines = original.split(newline)

    written: set[str] = set()
    out_lines: list[str] = []
    for line in src_lines:
        replaced = False
        for key in keys:
            if key in written:
                continue
            m = _key_line_re(key).match(line)
            if m:
                indent, before_eq, after_eq = m.group(1), m.group(2), m.group(3)
                # Preserve the existing alignment padding around '='.
                out_lines.append(
                    f"{indent}{key}{before_eq}={after_eq}{_format_value(key, values[key])}"
                )
                written.add(key)
                replaced = True
                break
        if not replaced:
            out_lines.append(line)

    # Any key with no live assignment line in the file → append under the marker.
    missing = [k for k in keys if k not in written]
    if missing:
        if out_lines and out_lines[-1].strip() != "":
            out_lines.append("")
        out_lines.append(marker)
        for k in missing:
            out_lines.append(f"{k} = {_format_value(k, values[k])}")

    try:
        p.write_text(newline.join(out_lines), encoding="utf-8")
    except OSError as e:
        # Restore from the backup we just made — never leave a half-written config.
        # (Only possible when a backup was taken; a no-backup stepper write that fails
        # leaves the original untouched anyway — write_text is the only mutation.)
        if backup_path is not None:
            try:
                shutil.copy2(backup_path, p)
            except OSError:
                pass
        raise ConfigWriteError(f"could not write {config_path}: {e}") from e

    return str(backup_path) if backup_path is not None else ""


def write_embed_keys(
    config_path: str,
    *,
    embed_base_url: str,
    embed_model: str,
    embed_dim: int,
) -> str:
    """
    Persist the three embedding keys into config.toml (the Connection tab).
    Thin wrapper over write_keys — behavior unchanged: same backup-first,
    in-place, comment-preserving write, scoped to the embed endpoint identity.
    """
    return write_keys(
        config_path,
        {
            "embed_base_url": embed_base_url,
            "embed_model": embed_model,
            "embed_dim": embed_dim,
        },
        marker="# embedding endpoint — set by the Connection tab",
    )


def _all_values_present_and_equal(file_text: str, values: dict) -> bool:
    """True iff EVERY key in `values` has a LIVE assignment line in file_text whose
    value already equals what we'd write (rendered by _format_value). Used to skip
    no-op writes. If any key is missing a live line, or any value differs, we
    must write — return False. A commented `# key = ...` line does not count as
    present (same rule as the rewriter), so the first real persist of a documented-but-
    commented default still happens. Conservative: anything uncertain → write."""
    lines = file_text.splitlines()
    for key, value in values.items():
        pattern = _key_line_re(key)  # ^(\s*)key(\s*)=(\s*).*$ — per-line, matched below
        current = None
        for line in lines:
            lm = pattern.match(line)
            if lm:
                current = line[lm.end(3):].strip()  # RHS after the '=' padding
                break
        if current is None:
            return False  # no live assignment line for this key → must append it
        if current != _format_value(key, value):
            return False  # value differs → must rewrite
    return True


def _next_backup_path(p: Path) -> Path:
    """First free `<name>.<n>.bak` so repeated saves keep a history, not clobber.
    Date.now() is unavailable to us in some contexts and an index is more useful
    than a timestamp for ordering anyway."""
    n = 1
    while True:
        candidate = p.with_name(f"{p.name}.{n}.bak")
        if not candidate.exists():
            return candidate
        n += 1
