#!/usr/bin/env python3
"""Configure claude-mem's transcript watcher to ingest Codex CLI sessions.

claude-mem ships a generic, config-driven transcript watcher (started by the
worker from ~/.claude-mem/transcript-watch.json) but no schema for Codex. This
writes one plus a single watch covering every Codex session, so Codex chats get
captured into memory the same way Claude Code and Cursor sessions are.

Why this repo needed it: ~/.codex/hooks.json on this machine is entirely
owned by Orca (every hook — SessionStart, UserPromptSubmit, PreToolUse,
PostToolUse, etc. — routes to .orca/agent-hooks/codex-hook.sh). claude-mem has
no hooks installed for Codex at all, so nothing was capturing Codex sessions
live. Rather than fight Orca for ownership of that file, this uses the same
transcript-tailing approach already proven for Cursor.

Codex's transcript format turns out to be *better* than Cursor's for this:
  - Each session's rollout-*.jsonl embeds the real `cwd` in its first line
    (type=session_meta), so project resolves correctly with no slug-decoding.
  - Tool calls (custom_tool_call) and their real outputs
    (custom_tool_call_output) are two separate lines paired by call_id, which
    claude-mem's tool_use/tool_result action pair already supports — so, unlike
    Cursor, Codex sessions get REAL observations with real tool output, not
    just a synthetic stand-in.
  - Session completion is one task_complete event per session (not per turn),
    so each session gets one summary — coarser than Cursor's per-turn summaries
    but appropriate to Codex's single-task-per-session model.

Known gap: Codex auto-injects framework content (AGENTS.md text, skills
catalogs) as literal role=user / role=developer turns. There is no reliable
schema-level way to distinguish these from real human messages (the field-path
matcher supports one field per rule, not compound conditions), so some
"prompts" captured will be this injected boilerplate rather than what you
actually typed. Same class of imperfection as Cursor's synthetic CursorChat
events — noted, not solved.

Usage:
    uv run backfill/setup_codex_watcher.py            # write config
    uv run backfill/setup_codex_watcher.py --dry-run  # preview
    uv run backfill/setup_codex_watcher.py --from-start  # replay existing files
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CODEX_SESSIONS_DIR = Path.home() / ".codex" / "sessions"
TRANSCRIPTS_CONFIG = Path.home() / ".claude-mem" / "transcript-watch.json"
TRANSCRIPT_STATE = Path.home() / ".claude-mem" / "transcript-watch-state.json"
CLAUDE_MEM_SETTINGS = Path.home() / ".claude-mem" / "settings.json"

# claude-mem field paths support fixed array indices but not iteration; a
# session line can carry multiple content blocks, so enumerate indices and let
# processEntry() fire one event per matching block (it has no `break`, unlike
# a switch — every matching schema event runs for a given line).
MAX_CONTENT_BLOCKS = 8


def build_codex_schema() -> dict:
    text_coalesce = {
        "coalesce": [
            {"path": f"payload.content[{i}].text"} for i in range(MAX_CONTENT_BLOCKS)
        ]
    }

    return {
        "name": "codex",
        "version": "1",
        "description": "Codex CLI session JSONL (~/.codex/sessions/**/*.jsonl)",
        # Lines carry no top-level session id field consistently; the watcher
        # derives it from the UUID embedded in the filename
        # (rollout-<timestamp>-<uuid>.jsonl), via extractSessionIdFromPath.
        "events": [
            # Real cwd, present on the first line of every session
            # (ordinal 0). Must be listed before session_init below —
            # events fire in file order, and handleSessionInit derives the
            # project from session.cwd, which this sets.
            {
                "name": "session_context",
                "match": {"path": "type", "equals": "session_meta"},
                "action": "session_context",
                "fields": {"cwd": {"path": "payload.cwd"}},
            },
            # role is present only on response_item/message payloads; it is
            # absent (undefined) on reasoning/custom_tool_call/
            # custom_tool_call_output, so this cannot mismatch those.
            {
                "name": "session_init",
                "match": {"path": "payload.role", "equals": "user"},
                "action": "session_init",
                "fields": {"prompt": text_coalesce},
            },
            {
                "name": "user_message",
                "match": {"path": "payload.role", "equals": "user"},
                "action": "user_message",
                "fields": {"message": text_coalesce},
            },
            {
                "name": "assistant_message",
                "match": {"path": "payload.role", "equals": "assistant"},
                "action": "assistant_message",
                "fields": {"message": text_coalesce},
            },
            {
                "name": "tool_call",
                "match": {"path": "payload.type", "equals": "custom_tool_call"},
                "action": "tool_use",
                "fields": {
                    "toolId": {"path": "payload.call_id"},
                    "toolName": {"path": "payload.name"},
                    "toolInput": {"path": "payload.input"},
                },
            },
            {
                "name": "tool_output",
                "match": {"path": "payload.type", "equals": "custom_tool_call_output"},
                "action": "tool_result",
                "fields": {
                    "toolId": {"path": "payload.call_id"},
                    # The whole output array (usually a status block plus the
                    # real content block), not a single coalesced element —
                    # coalesce keeps only the first non-empty block, which in
                    # practice is the "Script completed" wrapper, not the
                    # actual output.
                    "toolResponse": {"path": "payload.output"},
                },
            },
            # One per Codex session (task), not per turn — coarser than
            # Cursor's per-turn summaries but matches Codex's task-per-session
            # model.
            {
                "name": "task_complete",
                "match": {"path": "payload.type", "equals": "task_complete"},
                "action": "session_end",
            },
        ],
    }


def seed_offsets(dry_run: bool) -> tuple[int, int]:
    """Mark every Codex session file currently on disk as already-consumed.

    Mirrors the fix applied for Cursor: without this, startAtEnd=False would
    re-read every existing session transcript from byte 0 on first watcher
    start, re-ingesting all history. Stamping each file at its current size
    makes startAtEnd=False safe — history is treated as read, and only files
    that appear (or grow) afterward get processed.
    """
    state: dict = {}
    if TRANSCRIPT_STATE.exists():
        try:
            state = json.loads(TRANSCRIPT_STATE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            state = {}
    offsets = state.setdefault("offsets", {})

    seeded = existing = 0
    for path in CODEX_SESSIONS_DIR.glob("**/*.jsonl"):
        key = str(path)
        if key in offsets:
            existing += 1
            continue
        try:
            offsets[key] = path.stat().st_size
        except OSError:
            continue
        seeded += 1

    if not dry_run:
        TRANSCRIPT_STATE.parent.mkdir(parents=True, exist_ok=True)
        TRANSCRIPT_STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")
    return seeded, existing


def ensure_codex_ingestion_enabled(dry_run: bool) -> bool:
    """Set CLAUDE_MEM_CODEX_TRANSCRIPT_INGESTION=true.

    Not present in the /api/settings POST allowlist, so it has to be written
    to settings.json directly (same constraint hit earlier for the Chroma
    Cloud settings). Without this, claude-mem's own
    filterNativeHookBackedCodexWatches() strips any watch named/schema'd
    'codex' pointed at the canonical ~/.codex/sessions/**/*.jsonl path — a
    safeguard against double-capture when real native Codex hooks ARE wired
    to claude-mem. They are not, on this machine, so this flag is the
    documented way to opt in.

    Returns whether a change was made.
    """
    settings: dict = {}
    if CLAUDE_MEM_SETTINGS.exists():
        try:
            settings = json.loads(CLAUDE_MEM_SETTINGS.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            settings = {}

    if settings.get("CLAUDE_MEM_CODEX_TRANSCRIPT_INGESTION") == "true":
        return False

    settings["CLAUDE_MEM_CODEX_TRANSCRIPT_INGESTION"] = "true"
    if not dry_run:
        CLAUDE_MEM_SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        CLAUDE_MEM_SETTINGS.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--from-start",
        action="store_true",
        help="ingest existing session files from offset 0 (default: tail new content only)",
    )
    args = parser.parse_args()

    if not CODEX_SESSIONS_DIR.is_dir():
        raise SystemExit(f"No Codex sessions directory found at {CODEX_SESSIONS_DIR}")

    n_files = sum(1 for _ in CODEX_SESSIONS_DIR.glob("**/*.jsonl"))
    print(f"{n_files} Codex session file(s) found under {CODEX_SESSIONS_DIR}")

    changed = ensure_codex_ingestion_enabled(args.dry_run)
    print(
        f"CLAUDE_MEM_CODEX_TRANSCRIPT_INGESTION: {'set to true' if changed else 'already true'}"
    )

    existing: dict = {}
    if TRANSCRIPTS_CONFIG.exists():
        try:
            existing = json.loads(TRANSCRIPTS_CONFIG.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}

    schemas = {k: v for k, v in (existing.get("schemas") or {}).items() if k != "codex"}
    schemas["codex"] = build_codex_schema()
    other_watches = [w for w in (existing.get("watches") or []) if w.get("name") != "codex"]

    watch = {
        "name": "codex",
        "path": str(CODEX_SESSIONS_DIR / "**" / "*.jsonl"),
        "schema": "codex",
        # False (after seeding, below) so a session file that arrives already
        # complete — e.g. a background/async Codex run syncing in fully
        # formed — is still read from the start rather than skipped to EOF,
        # exactly the failure mode hit and fixed for Cursor cloud agents.
        "startAtEnd": args.from_start,
    }

    config = {
        "version": 1,
        "schemas": schemas,
        "watches": other_watches + [watch],
    }
    if existing.get("stateFile"):
        config["stateFile"] = existing["stateFile"]

    if not args.from_start:
        seeded, already = seed_offsets(args.dry_run)
        print(
            f"offset seeding: {seeded} existing session file(s) marked consumed, "
            f"{already} already tracked"
        )
        print("  -> new/growing files read from where they actually are; nothing re-ingested")

    if args.dry_run:
        print(f"\n--- would write to {TRANSCRIPTS_CONFIG} ---")
        print(json.dumps(config, indent=2)[:1500] + "\n...")
        return

    TRANSCRIPTS_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    TRANSCRIPTS_CONFIG.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nWrote {TRANSCRIPTS_CONFIG}")
    print("Restart the worker to pick it up:")
    print("  cd ~/.claude/plugins/marketplaces/thedotmack && npm run worker:restart")


if __name__ == "__main__":
    main()
