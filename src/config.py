"""
Config — settings for the recall-stack service.

Three layers, highest precedence first:
    1. RECALL_STACK_* environment variables   (per-run overrides; the verify
       scripts use these to point at throwaway temp dirs)
    2. config.toml                            (the human-editable source of truth)
    3. dataclass defaults                     (sane fallback if neither is set)

TOML chosen over YAML/JSON: built into Python 3.11+ (`tomllib`, zero deps,
READ-only — no accidental write-back mangling), typed (no YAML "no→False" /
ambiguous-float footguns), and comment-friendly so the *why* lives next to the
value. config.toml is gitignored (it can hold a real endpoint); config.toml.example
is the committed template.

EVERYTHING IS VALIDATED ON LOAD and fails LOUD with a clear message — never boot
with a garbage value (a corrupt or out-of-range setting must fail loudly, never
silently run; a bad threshold says "threshold must be 0–1, got 1.5").

Embedding portability: `embed_model` + `embed_dim` are config keys, not
hard-coded constants. To move to any OpenAI-/v1/embeddings-compatible endpoint
(LM Studio, vLLM, Ollama's OpenAI shim, OpenAI itself): set `embed_base_url`,
`embed_model`, `embed_dim` to match the served model. The dim is checked at
readiness and the model is stamped into each scope — so a config-vs-reality
mismatch fails loud, and you can never mix a corpus across two models.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

# Corpus root — gitignored, sibling to src/. Each scope is a Chroma collection.
_DEFAULT_MEMORY_DIR = str(Path(__file__).resolve().parent.parent / "memories")
# Codex store root — gitignored sibling holding codex.json (Phase 2).
_DEFAULT_CODEX_DIR = str(Path(__file__).resolve().parent.parent / "codex")
# config.toml lives at the repo root (sibling to src/). Overridable for tests.
_DEFAULT_CONFIG_PATH = str(Path(__file__).resolve().parent.parent / "config.toml")


class ConfigError(Exception):
    """A config value is missing or invalid. Raised on load — fail loud, never boot dirty."""


@dataclass(frozen=True)
class Config:
    # Embedding server (OpenAI /v1/embeddings-compatible).
    embed_base_url: str = "http://127.0.0.1:5559"
    embed_timeout: float = 30.0
    # Embedding MODEL + DIM (portability). Defaults match the SpindL-shared
    # snowflake-arctic-embed-l-v2.0 on llama.cpp. `embed_model` is sent in the
    # request (used by real OpenAI-compat servers; ignored by llama.cpp) AND stamped
    # into each scope as the mixing guard. `embed_dim` is checked at readiness.
    embed_model: str = "snowflake-arctic-embed-l-v2.0"
    embed_dim: int = 1024

    # Optional reranker pass (a SECOND, finer keep-or-drop gate AFTER the vector
    # threshold). Default OFF + behavior-preserving: with rerank_enabled False the
    # recall pipeline is byte-identical to the pipeline without the reranker
    # feature. The reranker is a SEPARATE hand-launched server (sibling of the
    # embedder, default 5562) that scores each survivor 0–1 (steady-absolute
    # P(yes), the transformers path); recall is a pure HTTP CLIENT that degrades
    # to unreranked when it's down.
    #   rerank_enabled    — the master toggle (intent: "call the reranker or don't").
    #   rerank_base_url   — the rerank server endpoint (/v1/rerank lives under it).
    #   rerank_model      — sent for /v1/rerank format-compat; the server ignores it.
    #   rerank_instruct   — the deployment-specific instruction recall owns; ""
    #                       → the server's sane default. The server stays a dumb scorer.
    #   rerank_threshold  — the keep-line: drop a survivor scoring BELOW this. Plain
    #                       linear 0–1 "pickiness dial". Default LOW (0.05): the scores
    #                       are bimodal (relevant cluster high, junk floors ~1e-5), so
    #                       a low line cuts the junk while keeping genuine hits. Tune by
    #                       eye in the /rerank/test Probe (0.75 was a proof-of-cut, not
    #                       the production value).
    #   rerank_timeout    — HTTP bound (B2 degrade): a hung/cold forward times out and
    #                       recall ships unreranked rather than stalling the turn.
    rerank_enabled: bool = False
    rerank_base_url: str = "http://127.0.0.1:5562"
    rerank_model: str = "default"
    rerank_instruct: str = ""
    rerank_threshold: float = 0.05
    rerank_timeout: float = 10.0

    # This service's own bind address.
    host: str = "127.0.0.1"  # loopback only (documented port for security audits)
    port: int = 5560  # recall-stack service port (5559 is the embed server)

    # Corpus + recall tuning.
    memory_dir: str = _DEFAULT_MEMORY_DIR
    codex_dir: str = _DEFAULT_CODEX_DIR
    # (The `scopes` allow-list is retired: recall now sweeps the store's per-scope
    # enable sidecar via store.enabled_scopes(), not a hand-typed allow-list. The
    # field + its env/toml parse + validator were removed in that cleanup.)
    top_k: int = 5
    relevance_threshold: float = 0.3  # 0=accept all, 1=exact only (cosine)

    # Phase 3 — lexical sweep (default OFF; the "weak bonus" secondary path).
    lexical_sweep_enabled: bool = False

    # Phase 3.5 — salience decay (anti-clutter). Default ON.
    salience_enabled: bool = True
    salience_floor: float = 0.1
    salience_decay: float = 0.5
    salience_recovery: float = 0.1

    # Conditional memory gate (time-windowed cross-memory dependency).
    # Default OFF so the feature is opt-in and behavior-preserving for an existing
    # corpus (no memory carries a gate until one is set via the Gate drawer). When
    # ON, a memory B with a `gate_on` ships only inside the window A opens. The
    # gate is a pure FILTER (never summons B) — see gate.py. `gate_window` is the
    # GLOBAL default window length (turns) a gated memory inherits when its own
    # metadata omits a per-memory `gate_window` override.
    gate_enabled: bool = False
    gate_window: int = 5

    # Per-memory relevance-threshold floor (the low-VRAM discrimination tier;
    # twin of the reranker pass). The MASTER mode toggle: OFF (default) →
    # every memory obeys the global relevance_threshold, byte-identical to the
    # pipeline without the floor feature; ON → a memory carrying a
    # `relevance_floor` in its metadata is held to max(global, floor) —
    # stricter-only, a floor can never loosen the global bar, and a raised global
    # auto-lifts every floor below it. Value-presence is the per-memory opt-in
    # (NO per-memory toggle); a floor of 0 IS no floor (the max() identity), so
    # writing 0 clears it.
    relevance_floor_enabled: bool = False

    # Phase 5 — ingest-stage chunking. Per-chunk approximate token cap
    # (tiktoken cl100k_base) + overlap carried across a FORCED window split. Both
    # are runtime-tunable via the Controls tab (ServiceState); these are the boot
    # defaults. ~450 leaves headroom under arctic's `-c 2048`; ~10% overlap.
    chunk_max_tokens: int = 450
    chunk_overlap: int = 45

    # Oversized-input recall guard. When the raw user prompt
    # exceeds this (tiktoken cl100k_base count), the /recall endpoint SKIPS
    # retrieval entirely — no embed (would silently truncate + dilute past the
    # embed server's context cap) AND no lexical sweep (a giant paste is a keyword
    # minefield) — and emits an explicit "skipped, input too large" marker instead
    # of a silently-empty block. Runtime-tunable via the Controls-tab stepper
    # (ServiceState). Default 3000 = a conservative floor under the live embed
    # server's `-c 4096` (Qwen3-Embedding-4B), with deliberate headroom
    # so tiktoken's ~10–30% under-count vs the model's real tokenizer can NEVER let
    # an over-cap input slip the gate. Recalibrate if the served `-c` changes.
    max_input_tokens: int = 3000


# ── TOML + env loading ────────────────────────────────────────────────────


def _load_toml(path: str) -> dict:
    """Read config.toml if present. Missing file → {} (defaults+env still apply).
    A malformed TOML file fails LOUD (ConfigError) rather than silently ignored."""
    p = Path(path)
    if not p.exists():
        return {}
    try:
        with open(p, "rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"config.toml is malformed: {e}") from e


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_config(config_path: str | None = None) -> Config:
    """
    Build Config with precedence env > config.toml > default, then validate.

    config_path overrides where config.toml is read from (env
    RECALL_STACK_CONFIG_PATH, else the repo-root default). Pass it in tests to
    point at a throwaway TOML.
    """
    path = config_path or os.environ.get("RECALL_STACK_CONFIG_PATH", _DEFAULT_CONFIG_PATH)
    toml = _load_toml(path)

    # Helper: env var > toml key > dataclass default, with a type caster.
    def pick(env_name: str, toml_key: str, default, cast):
        if env_name in os.environ:
            return cast(os.environ[env_name])
        if toml_key in toml:
            return cast(toml[toml_key])
        return default

    d = Config  # defaults

    try:
        cfg = Config(
            embed_base_url=pick("RECALL_STACK_EMBED_URL", "embed_base_url", d.embed_base_url, str),
            embed_timeout=pick("RECALL_STACK_EMBED_TIMEOUT", "embed_timeout", d.embed_timeout, float),
            embed_model=pick("RECALL_STACK_EMBED_MODEL", "embed_model", d.embed_model, str),
            embed_dim=pick("RECALL_STACK_EMBED_DIM", "embed_dim", d.embed_dim, int),
            # Reranker pass (default OFF; rerank_enabled gates the rest).
            rerank_enabled=_env_bool("RECALL_STACK_RERANK", bool(toml.get("rerank_enabled", d.rerank_enabled))),
            rerank_base_url=pick("RECALL_STACK_RERANK_URL", "rerank_base_url", d.rerank_base_url, str),
            rerank_model=pick("RECALL_STACK_RERANK_MODEL", "rerank_model", d.rerank_model, str),
            rerank_instruct=pick("RECALL_STACK_RERANK_INSTRUCT", "rerank_instruct", d.rerank_instruct, str),
            rerank_threshold=pick("RECALL_STACK_RERANK_THRESHOLD", "rerank_threshold", d.rerank_threshold, float),
            rerank_timeout=pick("RECALL_STACK_RERANK_TIMEOUT", "rerank_timeout", d.rerank_timeout, float),
            host=pick("RECALL_STACK_HOST", "host", d.host, str),
            port=pick("RECALL_STACK_PORT", "port", d.port, int),
            memory_dir=pick("RECALL_STACK_MEMORY_DIR", "memory_dir", d.memory_dir, str),
            codex_dir=pick("RECALL_STACK_CODEX_DIR", "codex_dir", d.codex_dir, str),
            top_k=pick("RECALL_STACK_TOP_K", "top_k", d.top_k, int),
            relevance_threshold=pick("RECALL_STACK_THRESHOLD", "relevance_threshold", d.relevance_threshold, float),
            lexical_sweep_enabled=_env_bool("RECALL_STACK_SWEEP", bool(toml.get("lexical_sweep_enabled", d.lexical_sweep_enabled))),
            salience_enabled=_env_bool("RECALL_STACK_SALIENCE", bool(toml.get("salience_enabled", d.salience_enabled))),
            salience_floor=pick("RECALL_STACK_SALIENCE_FLOOR", "salience_floor", d.salience_floor, float),
            salience_decay=pick("RECALL_STACK_SALIENCE_DECAY", "salience_decay", d.salience_decay, float),
            salience_recovery=pick("RECALL_STACK_SALIENCE_RECOVERY", "salience_recovery", d.salience_recovery, float),
            gate_enabled=_env_bool("RECALL_STACK_GATE", bool(toml.get("gate_enabled", d.gate_enabled))),
            gate_window=pick("RECALL_STACK_GATE_WINDOW", "gate_window", d.gate_window, int),
            relevance_floor_enabled=_env_bool("RECALL_STACK_FLOOR", bool(toml.get("relevance_floor_enabled", d.relevance_floor_enabled))),
            chunk_max_tokens=pick("RECALL_STACK_CHUNK_MAX_TOKENS", "chunk_max_tokens", d.chunk_max_tokens, int),
            chunk_overlap=pick("RECALL_STACK_CHUNK_OVERLAP", "chunk_overlap", d.chunk_overlap, int),
            max_input_tokens=pick("RECALL_STACK_MAX_INPUT_TOKENS", "max_input_tokens", d.max_input_tokens, int),
        )
    except (ValueError, TypeError) as e:
        # A non-numeric port, un-floatable threshold, etc. — fail loud with the cause.
        raise ConfigError(f"config value has the wrong type: {e}") from e

    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    """Range/sanity checks. Raise ConfigError with a human message on any violation."""
    errs: list[str] = []
    if not cfg.embed_base_url.startswith(("http://", "https://")):
        errs.append(f"embed_base_url must be an http(s) URL, got {cfg.embed_base_url!r}")
    if cfg.embed_dim <= 0:
        errs.append(f"embed_dim must be a positive integer, got {cfg.embed_dim}")
    if not cfg.embed_model:
        errs.append("embed_model must be a non-empty string (it stamps the corpus guard)")
    if not (0.0 <= cfg.relevance_threshold <= 1.0):
        errs.append(f"relevance_threshold must be 0–1, got {cfg.relevance_threshold}")
    # Reranker endpoint + keep-line. The threshold is the same 0–1 family
    # as relevance_threshold (a linear pickiness dial); the URL must be http(s) like
    # embed_base_url. rerank_model is sent for format-compat (the server ignores it),
    # so an empty model is allowed here — unlike embed_model, it stamps nothing.
    if not cfg.rerank_base_url.startswith(("http://", "https://")):
        errs.append(f"rerank_base_url must be an http(s) URL, got {cfg.rerank_base_url!r}")
    if not (0.0 <= cfg.rerank_threshold <= 1.0):
        errs.append(f"rerank_threshold must be 0–1, got {cfg.rerank_threshold}")
    if cfg.rerank_timeout <= 0:
        errs.append(f"rerank_timeout must be > 0, got {cfg.rerank_timeout}")
    if cfg.top_k < 1:
        errs.append(f"top_k must be ≥ 1, got {cfg.top_k}")
    if not (1 <= cfg.port <= 65535):
        errs.append(f"port must be 1–65535, got {cfg.port}")
    if cfg.embed_timeout <= 0:
        errs.append(f"embed_timeout must be > 0, got {cfg.embed_timeout}")
    for name, val in (("salience_floor", cfg.salience_floor), ("salience_decay", cfg.salience_decay), ("salience_recovery", cfg.salience_recovery)):
        if not (0.0 <= val <= 1.0):
            errs.append(f"{name} must be 0–1, got {val}")
    # The global gate window must be at least 1 turn (a 0/negative
    # window could never open, silently breaking every gated memory).
    if cfg.gate_window < 1:
        errs.append(f"gate_window must be ≥ 1, got {cfg.gate_window}")
    # Chunking: mirror the chunker's own floor (8) + overlap<cap invariant,
    # so a bad config fails at boot instead of at the first ingest.
    if cfg.chunk_max_tokens < 8:
        errs.append(f"chunk_max_tokens must be ≥ 8, got {cfg.chunk_max_tokens}")
    if not (0 <= cfg.chunk_overlap < cfg.chunk_max_tokens):
        errs.append(f"chunk_overlap must be in [0, chunk_max_tokens={cfg.chunk_max_tokens}), got {cfg.chunk_overlap}")
    # The oversized-input gate must be a positive token count (a 0 or
    # negative cap would skip recall on EVERYTHING, silently killing the feature).
    if cfg.max_input_tokens < 1:
        errs.append(f"max_input_tokens must be >= 1, got {cfg.max_input_tokens}")
    if errs:
        raise ConfigError("invalid config:\n  - " + "\n  - ".join(errs))
