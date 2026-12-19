#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx>=0.27", "tqdm>=4.66"]
# ///
"""Configure claude-mem's transcript watcher to ingest Cursor chats.

claude-mem already ships a generic, config-driven transcript watcher (started
by the worker from ~/.claude-mem/transcript-watch.json). It ships with an empty
watches list, so it never runs. This writes a Cursor schema + one watch per Cursor workspace so
Cursor conversations are captured continuously, the same way Claude Code
sessions are.

Why this is needed even though Cursor hooks exist:
  - Cursor's hook API only fires on shell / MCP / file-edit, and hooks do not
    run at all in Cursor *cloud agents*. Recent audit: 9 Cursor conversations
    on disk vs 3 captured by hooks.
  - Cursor writes a complete JSONL transcript per conversation under
    ~/.cursor/projects/<slug>/agent-transcripts/<uuid>/<uuid>.jsonl — including
    cloud agent sessions, which sync down locally. That file is ground truth.

What this DOES fix: coverage (every conversation, including cloud agents) and
session summaries built from the full transcript.

What it CANNOT fix: observations. Cursor transcripts record tool *calls* but
never tool *results*, and claude-mem only emits an observation when a tool
response exists (processor.ts handleToolUse). So the live hooks remain the only
source of real Cursor observations — keep them installed.

Usage:
    uv run backfill/setup_cursor_watcher.py            # write config
    uv run backfill/setup_cursor_watcher.py --dry-run  # preview
    uv run backfill/setup_cursor_watcher.py --from-start  # replay existing files
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backfill_memory import _decode_path_slug, _slug_tail_name

CURSOR_PROJECTS_DIR = Path.home() / ".cursor" / "projects"
TRANSCRIPTS_CONFIG = Path.home() / ".claude-mem" / "transcript-watch.json"
TRANSCRIPT_STATE = Path.home() / ".claude-mem" / "transcript-watch-state.json"

# Stand-in parent for Cursor workspaces that no longer exist on disk. Never
# created or read — only its basename matters, as the project label.
SYNTHETIC_WORKSPACE_ROOT = Path("/cursor-workspaces")

# Cursor packs several content blocks into one JSONL line and claude-mem's
# field paths support fixed indices but not iteration. processEntry() fires
# EVERY matching schema event for a line (no break), so enumerating indices
# expands one line into one event per block. Assistant text events land in
# order, so the last non-empty block wins as lastAssistantMessage.
MAX_CONTENT_BLOCKS = 8


def build_cursor_schema() -> dict:
    user_text = {
        "coalesce": [
            {"path": f"message.content[{i}].text"} for i in range(MAX_CONTENT_BLOCKS)
        ]
        + [{"path": "message.content"}]
    }

    events: list[dict] = [
        # MUST come first. Without a session_init the session row is created
        # lazily by the summarize call, which passes an empty project — memory
        # then lands under project "". session_init runs sessionInitHandler with
        # session.cwd (from watch.workspace), so the project resolves correctly.
        # Fires per user message, matching Claude Code's UserPromptSubmit
        # cadence; creation is idempotent on contentSessionId.
        {
            "name": "session_init",
            "match": {"path": "role", "equals": "user"},
            "action": "session_init",
            "fields": {"prompt": user_text},
        },
        {
            "name": "user_message",
            "match": {"path": "role", "equals": "user"},
            "action": "user_message",
            "fields": {"message": user_text},
        },
    ]

    for i in range(MAX_CONTENT_BLOCKS):
        events.append(
            {
                "name": f"assistant_text_{i}",
                "match": {"path": f"message.content[{i}].type", "equals": "text"},
                "action": "assistant_message",
                "fields": {"message": {"path": f"message.content[{i}].text"}},
            }
        )

    # Cursor emits {"type":"turn_ended"} per assistant turn — the same cadence
    # as Claude Code's Stop hook, which is what drives claude-mem summaries.
    # Multiple summaries per session is normal and matches Claude Code.
    events.append(
        {
            "name": "turn_ended",
            "match": {"path": "type", "equals": "turn_ended"},
            "action": "session_end",
        }
    )

    return {
        "name": "cursor",
        "version": "1",
        "description": "Cursor agent-transcript JSONL (role/message.content blocks)",
        # Lines carry no session id; the watcher derives it from the UUID in the
        # file path (watcher.extractSessionIdFromPath).
        "events": events,
    }


def discover_watches(from_start: bool) -> list[dict]:
    watches: list[dict] = []
    if not CURSOR_PROJECTS_DIR.is_dir():
        return watches

    for project_dir in sorted(CURSOR_PROJECTS_DIR.iterdir()):
        if not (project_dir / "agent-transcripts").is_dir():
            continue
        slug = project_dir.name
        # A single watch cannot attribute per-project (lines carry no cwd and
        # watch.workspace is a static value), so emit one watch per workspace
        # with the decoded absolute path as its workspace.
        decoded = _decode_path_slug(slug)
        watch: dict = {
            "name": "cursor",
            "path": str(project_dir / "agent-transcripts" / "**" / "*.jsonl"),
            "schema": "cursor",
            # startAtEnd=False is required for Cursor CLOUD agent sessions: their
            # transcripts sync down already complete, so a watcher that seeks to
            # EOF on discovery skips the entire conversation. Reading new files
            # from offset 0 captures them. Safe only because seed_offsets() marks
            # every pre-existing transcript as already-consumed first — otherwise
            # this would re-ingest all history and duplicate summaries.
            "startAtEnd": from_start,
        }
        # `workspace` must ALWAYS be set. handleSessionInit() passes only cwd to
        # sessionInitHandler, which derives the project from that cwd — it never
        # reads watch.project. With no workspace, cwd falls back to the worker's
        # own process.cwd(), so every such session would be filed under
        # "claude-mem" instead of its real project.
        if decoded:
            watch["workspace"] = str(decoded)
        else:
            # Workspace is gone from disk (deleted/renamed). getProjectName()
            # falls back to the path basename when a dir isn't in a git repo, so
            # a synthetic path still yields the right project label.
            watch["workspace"] = str(SYNTHETIC_WORKSPACE_ROOT / _slug_tail_name(slug))
        watches.append(watch)

    return watches


def seed_offsets(dry_run: bool) -> tuple[int, int]:
    """Mark every transcript currently on disk as already-consumed.

    The watcher resumes a file from `state.offsets[path]` when one is recorded,
    and only falls back to startAtEnd/0 when it isn't. Stamping each existing
    file at its current byte size therefore makes startAtEnd=False safe: history
    is treated as read, while any file that appears later (a synced cloud agent
    transcript) has no offset and gets read from the beginning.

    Returns (newly_seeded, already_present).
    """
    state = {}
    if TRANSCRIPT_STATE.exists():
        try:
            state = json.loads(TRANSCRIPT_STATE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            state = {}
    offsets = state.setdefault("offsets", {})

    seeded = existing = 0
    for path in CURSOR_PROJECTS_DIR.glob("*/agent-transcripts/**/*.jsonl"):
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--from-start",
        action="store_true",
        help="ingest existing transcript files from offset 0 (default: tail new content only)",
    )
    args = parser.parse_args()

    watches = discover_watches(args.from_start)
    if not watches:
        raise SystemExit(f"No Cursor transcript directories found under {CURSOR_PROJECTS_DIR}")

    # Preserve any non-Cursor watches/schemas already configured.
    existing: dict = {}
    if TRANSCRIPTS_CONFIG.exists():
        try:
            existing = json.loads(TRANSCRIPTS_CONFIG.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}

    schemas = {k: v for k, v in (existing.get("schemas") or {}).items() if k != "cursor"}
    schemas["cursor"] = build_cursor_schema()
    other_watches = [w for w in (existing.get("watches") or []) if w.get("name") != "cursor"]

    config = {
        "version": 1,
        "schemas": schemas,
        "watches": other_watches + watches,
    }
    if existing.get("stateFile"):
        config["stateFile"] = existing["stateFile"]

    resolved = [w.get("workspace") or f"(project: {w.get('project')})" for w in watches]
    print(f"{len(watches)} Cursor workspace(s) to watch:")
    for r in resolved:
        print(f"  {r}")

    # Must happen before the config lands, so there is no window where the
    # watcher could see startAtEnd=False with un-seeded history.
    if not args.from_start:
        seeded, already = seed_offsets(args.dry_run)
        print(
            f"\noffset seeding: {seeded} existing transcript(s) marked consumed, "
            f"{already} already tracked"
        )
        print("  → new files (incl. synced cloud-agent transcripts) read from offset 0")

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
