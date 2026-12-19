#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx>=0.27", "tqdm>=4.66"]
# ///
"""Backfill claude-mem memory from historical Claude Code, Cursor, AND Codex chats.

Two phases:

  extract  Parse raw Claude Code transcripts (~/.claude/projects/<proj>/*.jsonl)
           into normalized session files under data/claude_code_sessions/, export
           + normalize Cursor chat history (via export_cursor_chats.py) into
           data/cursor_export/ (raw) and data/cursor_sessions/ (normalized), and
           parse raw Codex CLI transcripts (~/.codex/sessions/**/*.jsonl) into
           data/codex_sessions/ (no export step needed — already plain JSONL).
           Cursor chats have no tool stream, so each assistant reply becomes a
           "CursorChat" observation event — that pushes the conversation content
           through the same AI compression pipeline as live tool observations.
           Codex sessions DO carry real tool output (paired by call_id), so
           they backfill as genuine observations, not synthetic stand-ins.
  ingest   Replay each extracted session against the local claude-mem worker
           using the same HTTP contract the live hooks use, so backfilled
           memory is compressed/stored in exactly the same format as new
           sessions:

             POST /api/sessions/init          (one call per user prompt)
             POST /api/sessions/observations  (one call per tool use)
             POST /api/sessions/summarize     (once at session end)

           Sessions are replayed in parallel batches (--workers) with tqdm
           progress. A manifest records completed sessions so reruns resume
           where they left off.

  run      extract + ingest.

NOTE: ingestion triggers claude-mem's AI compression per session (via whatever
provider claude-mem is configured with), so backfilling N sessions costs real
model calls. Use --limit / --project to scope, and --dry-run to preview.

Usage (deps auto-resolved from the inline script metadata):
    uv run backfill/backfill_memory.py run --workers 4
    uv run backfill/backfill_memory.py extract --project claude-mem
    uv run backfill/backfill_memory.py ingest --limit 10 --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterator

import httpx
from tqdm import tqdm

import export_cursor_chats

CLAUDE_PROJECTS_DIR = Path.home() / ".claude" / "projects"
CLAUDE_MEM_SETTINGS = Path.home() / ".claude-mem" / "settings.json"
DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
DATA_DIR = DATA_ROOT / "claude_code_sessions"
CURSOR_EXPORT_DIR = DATA_ROOT / "cursor_export"
CURSOR_SESSIONS_DIR = DATA_ROOT / "cursor_sessions"
CODEX_SESSIONS_ROOT = Path.home() / ".codex" / "sessions"
CODEX_SESSIONS_DIR = DATA_ROOT / "codex_sessions"
MANIFEST_PATH = DATA_ROOT / "manifest.json"

PLATFORM_SOURCE = "claude-code"
DEFAULT_WORKER_PORT = 37701

# Mirrors MAX_USER_PROMPT_BYTES in claude-mem's SessionRoutes.
MAX_PROMPT_CHARS = 256 * 1024

# Prompts that are local-command noise, not real user intent. The live
# UserPromptSubmit hook never fires for these; skip them so backfilled
# prompt numbering matches what a live session would have recorded.
PROMPT_SKIP_MARKERS = (
    "<command-name>",
    "<command-message>",
    "<local-command-stdout>",
    "<local-command-caveat>",
    "[Request interrupted",
)


# --------------------------------------------------------------------------
# Phase 1: extract
# --------------------------------------------------------------------------

def _text_of_blocks(content: Any) -> str:
    """Flatten a message content value (string or block list) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts)
    return ""


def _tool_result_payload(block: dict, line_result: Any) -> Any:
    """Best-available tool response: the line-level parsed toolUseResult when
    unambiguous, else the tool_result block's content flattened to text."""
    if line_result is not None:
        return line_result
    content = block.get("content")
    if isinstance(content, (str, dict)):
        return content
    if isinstance(content, list):
        return _text_of_blocks(content)
    return content


def extract_session(jsonl_path: Path) -> dict | None:
    """Parse one transcript file into a normalized session dict, or None if
    the session contains nothing worth ingesting."""
    session_id = jsonl_path.stem
    cwd: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    last_assistant: str | None = None
    events: list[dict] = []
    # tool_use id -> index into events, so results can be attached when the
    # matching tool_result line arrives.
    open_tools: dict[str, int] = {}

    with jsonl_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue

            rec_type = rec.get("type")
            if rec_type not in ("user", "assistant"):
                continue
            # Sidechains are subagent traffic; the live flow tags those with
            # agentId and they never become top-level session memory.
            if rec.get("isSidechain"):
                continue

            ts = rec.get("timestamp")
            if ts:
                started_at = started_at or ts
                ended_at = ts
            if rec.get("cwd") and not cwd:
                cwd = rec["cwd"]

            msg = rec.get("message") or {}
            content = msg.get("content")

            if rec_type == "assistant":
                if not isinstance(content, list):
                    continue
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text" and block.get("text", "").strip():
                        last_assistant = block["text"]
                    elif block.get("type") == "tool_use":
                        events.append({
                            "kind": "tool",
                            "tool_use_id": block.get("id"),
                            "name": block.get("name"),
                            "input": block.get("input"),
                            "response": None,
                            "ts": ts,
                        })
                        if block.get("id"):
                            open_tools[block["id"]] = len(events) - 1
                continue

            # rec_type == "user"
            if isinstance(content, list):
                result_blocks = [
                    b for b in content
                    if isinstance(b, dict) and b.get("type") == "tool_result"
                ]
                if result_blocks:
                    # toolUseResult is line-level; only trust it when the line
                    # carries a single tool_result block.
                    line_result = rec.get("toolUseResult") if len(result_blocks) == 1 else None
                    for block in result_blocks:
                        idx = open_tools.pop(block.get("tool_use_id"), None)
                        if idx is not None:
                            events[idx]["response"] = _tool_result_payload(block, line_result)
                    continue

            if rec.get("isMeta") or rec.get("isCompactSummary"):
                continue

            text = _text_of_blocks(content)
            if any(marker in text for marker in PROMPT_SKIP_MARKERS):
                continue
            if not text.strip():
                # Image-only prompts: the live hook substitutes this token.
                if isinstance(content, list) and any(
                    isinstance(b, dict) and b.get("type") == "image" for b in content
                ):
                    text = "[media prompt]"
                else:
                    continue
            events.append({"kind": "prompt", "text": text, "ts": ts})

    prompts = sum(1 for e in events if e["kind"] == "prompt")
    tools = sum(1 for e in events if e["kind"] == "tool")
    if prompts == 0 and tools == 0:
        return None

    return {
        "session_id": session_id,
        "source_file": str(jsonl_path),
        "cwd": cwd,
        "project": resolve_project_name(cwd),
        "started_at": started_at,
        "ended_at": ended_at,
        "last_assistant_message": last_assistant,
        "counts": {"prompts": prompts, "tools": tools},
        "events": events,
    }


_project_name_cache: dict[str, str] = {}


def resolve_project_name(cwd: str | None) -> str:
    """Match claude-mem's getProjectName: basename of the git repo root when
    cwd is inside a repo, else basename of cwd."""
    if not cwd:
        return "unknown-project"
    if cwd in _project_name_cache:
        return _project_name_cache[cwd]
    name_source = cwd
    if Path(cwd).is_dir():
        try:
            root = subprocess.run(
                ["git", "-C", cwd, "rev-parse", "--show-toplevel"],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip()
            if root:
                name_source = root
        except (OSError, subprocess.TimeoutExpired):
            pass
    name = Path(name_source).name or "unknown-project"
    _project_name_cache[cwd] = name
    return name


def iter_transcripts(claude_dir: Path, project_filter: str | None) -> Iterator[Path]:
    for project_dir in sorted(claude_dir.iterdir()):
        if not project_dir.is_dir():
            continue
        # claude-mem's internal observer agent transcripts — ingesting these
        # would feed claude-mem its own compression sessions.
        if "claude-mem-observer-sessions" in project_dir.name:
            continue
        for jsonl in sorted(project_dir.glob("*.jsonl")):
            if project_filter and project_filter not in project_dir.name:
                continue
            yield jsonl


def cmd_extract(args: argparse.Namespace) -> None:
    claude_dir = Path(args.claude_dir).expanduser()
    if not claude_dir.is_dir():
        sys.exit(f"Transcript directory not found: {claude_dir}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    transcripts = list(iter_transcripts(claude_dir, args.project))
    written = skipped = 0
    for jsonl in tqdm(transcripts, desc="extract", unit="session"):
        out_path = DATA_DIR / jsonl.parent.name / f"{jsonl.stem}.json"
        if out_path.exists() and not args.force:
            skipped += 1
            continue
        session = extract_session(jsonl)
        if session is None:
            skipped += 1
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(session, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        written += 1
    print(f"extract: wrote {written} session(s), skipped {skipped}, into {DATA_DIR}")
    extract_cursor(force=args.force, project_filter=args.project)
    extract_codex(force=args.force, project_filter=args.project)


# --------------------------------------------------------------------------
# Phase 1b: Cursor chats
# --------------------------------------------------------------------------

def _cursor_block_role(block: dict) -> str:
    role = block.get("role")
    if isinstance(role, str) and role:
        return role
    return export_cursor_chats.BUBBLE_ROLE.get(block.get("type"), "unknown")


def _cursor_block_text(block: Any) -> str:
    if not isinstance(block, dict):
        return ""
    text = block.get("text")
    if isinstance(text, str) and text.strip():
        return text
    return export_cursor_chats.extract_message_text(block)


def _cursor_context_paths(block: dict) -> Iterator[str]:
    context = block.get("context")
    if not isinstance(context, dict):
        return
    for key in ("fileSelections", "selections"):
        for sel in context.get(key) or []:
            if isinstance(sel, dict):
                uri = sel.get("uri")
                if isinstance(uri, dict) and isinstance(uri.get("fsPath"), str):
                    yield uri["fsPath"]


def _cursor_project_and_cwd(payload: dict, blocks: list) -> tuple[str, str | None]:
    """Best-effort project/cwd: file paths referenced in the chat, then the
    agent-transcript project slug, then a generic bucket."""
    for block in blocks:
        if not isinstance(block, dict):
            continue
        for fs_path in _cursor_context_paths(block):
            directory = Path(fs_path)
            if not directory.is_dir():
                directory = directory.parent
            if directory.is_dir():
                return resolve_project_name(str(directory)), str(directory)
    slug = payload.get("project")
    if isinstance(slug, str) and slug:
        decoded = _decode_path_slug(slug)
        if decoded:
            return resolve_project_name(str(decoded)), str(decoded)
        return _slug_tail_name(slug), None
    return "cursor-chats", None


def _decode_path_slug(slug: str) -> Path | None:
    """Cursor names project dirs by slugging the workspace path ('/' -> '-').
    Directory names may themselves contain dashes, so decode by walking the
    filesystem, greedily matching existing directories with backtracking."""
    parts = slug.strip("-").split("-")

    def walk(base: Path, i: int) -> Path | None:
        if i == len(parts):
            return base
        for j in range(len(parts), i, -1):
            candidate = base / "-".join(parts[i:j])
            if candidate.is_dir():
                found = walk(candidate, j)
                if found:
                    return found
        return None

    return walk(Path("/"), 0)


def _slug_tail_name(slug: str) -> str:
    """Fallback for slugs whose workspace no longer exists: walk to the deepest
    directory that still exists and treat the leftover tail as the project name
    (e.g. 'Users-x-Documents-projects-crucible-crucible' -> 'crucible')."""
    parts = slug.strip("-").split("-")
    base, i = Path("/"), 0
    while i < len(parts):
        for j in range(len(parts), i, -1):
            candidate = base / "-".join(parts[i:j])
            if candidate.is_dir():
                base, i = candidate, j
                break
        else:
            break
    return "-".join(parts[i:]) or slug


def normalize_cursor_payload(payload: dict, fallback_id: str) -> dict | None:
    """Map one exported Cursor chat to the normalized session schema."""
    if payload.get("metadataOnly"):
        return None
    blocks = payload.get("messages") or []
    if not blocks:
        return None

    source = payload.get("source")
    if source == "composer":
        session_id = f"cursor-{payload.get('composerId') or fallback_id}"
    elif source == "agent_transcript":
        session_id = f"cursor-agent-{payload.get('transcriptId') or fallback_id}"
    else:
        session_id = f"cursor-legacy-{fallback_id}"

    created = payload.get("createdAt")
    iso = None
    if isinstance(created, (int, float)):
        import datetime as _dt
        iso = _dt.datetime.fromtimestamp(created / 1000).isoformat()

    events: list[dict] = []
    last_prompt: str | None = None
    last_assistant: str | None = None
    for block in blocks:
        text = _cursor_block_text(block)
        if not text.strip():
            continue
        role = _cursor_block_role(block)
        if role == "user":
            events.append({"kind": "prompt", "text": text, "ts": iso})
            last_prompt = text
        elif role == "assistant":
            last_assistant = text
            # No tool stream in Cursor chats — carry the assistant reply as a
            # synthetic observation so the content reaches the compressor.
            events.append({
                "kind": "tool",
                "tool_use_id": None,
                "name": "CursorChat",
                "input": {"prompt_excerpt": (last_prompt or "")[:500]},
                "response": text,
                "ts": iso,
            })
    if not events:
        return None

    project, cwd = _cursor_project_and_cwd(payload, blocks)
    return {
        "session_id": session_id,
        "source_file": payload.get("sourcePath") or f"cursor:{source}",
        "platform_source": "cursor",
        "cwd": cwd,
        "project": project,
        "started_at": iso,
        "ended_at": iso,
        "last_assistant_message": last_assistant,
        "counts": {
            "prompts": sum(1 for e in events if e["kind"] == "prompt"),
            "tools": sum(1 for e in events if e["kind"] == "tool"),
        },
        "events": events,
    }


def extract_cursor(force: bool, project_filter: str | None) -> None:
    export_cursor_chats.CursorExporter(CURSOR_EXPORT_DIR).run()
    CURSOR_SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

    payload_files = (
        sorted(CURSOR_EXPORT_DIR.glob("composer/*.json"))
        + sorted(CURSOR_EXPORT_DIR.glob("legacy/*.json"))
        + sorted(CURSOR_EXPORT_DIR.glob("agent/*/*.json"))
    )
    written = skipped = 0
    for path in tqdm(payload_files, desc="cursor", unit="chat"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            skipped += 1
            continue
        session = normalize_cursor_payload(payload, fallback_id=path.stem)
        if session is None:
            skipped += 1
            continue
        if project_filter and project_filter not in session["project"]:
            skipped += 1
            continue
        out_path = CURSOR_SESSIONS_DIR / f"{session['session_id']}.json"
        if out_path.exists() and not force:
            skipped += 1
            continue
        out_path.write_text(
            json.dumps(session, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        written += 1
    print(f"cursor: wrote {written} session(s), skipped {skipped}, into {CURSOR_SESSIONS_DIR}")


# --------------------------------------------------------------------------
# Phase 1c: Codex CLI sessions
# --------------------------------------------------------------------------

# Framework-injected pseudo-user content Codex writes as literal role=user
# turns (AGENTS.md dumps, skills catalogs). The live transcript watcher
# (setup_codex_watcher.py) can't filter this — its field-path matcher only
# checks one path per rule — but here in Python there's no such constraint,
# so skip it outright rather than backfilling it as if you'd typed it.
CODEX_PROMPT_SKIP_MARKERS = (
    "# AGENTS.md instructions for",
    "<skills_instructions>",
    "<environment_context>",
)


def _codex_message_text(payload: dict) -> str:
    content = payload.get("content")
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "\n".join(parts)


def extract_codex_session(jsonl_path: Path) -> dict | None:
    """Parse one Codex rollout-*.jsonl into a normalized session dict.

    Mirrors extract_session()'s shape exactly so replay_session() and
    load_extracted_sessions() need no Codex-specific handling. Unlike Cursor,
    Codex needs no separate export/decode step — the files are already plain
    JSONL — and unlike Cursor, tool calls (custom_tool_call) and their real
    outputs (custom_tool_call_output) are two lines paired by call_id, giving
    genuine observations with real tool output rather than a synthetic
    stand-in.
    """
    session_id = jsonl_path.stem
    cwd: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    last_assistant: str | None = None
    events: list[dict] = []
    # call_id -> index into events, exactly like extract_session()'s
    # open_tools: the call line lands first, the output line (same call_id)
    # arrives later and fills in the response.
    open_tools: dict[str, int] = {}

    with jsonl_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue

            ts = rec.get("timestamp")
            if ts:
                started_at = started_at or ts
                ended_at = ts

            rec_type = rec.get("type")

            if rec_type == "session_meta":
                meta_cwd = rec.get("payload", {}).get("cwd")
                if meta_cwd and not cwd:
                    cwd = meta_cwd
                continue

            if rec_type != "response_item":
                continue

            payload = rec.get("payload")
            if not isinstance(payload, dict):
                continue
            item_type = payload.get("type")

            if item_type == "message":
                role = payload.get("role")
                text = _codex_message_text(payload)
                if role == "assistant":
                    if text.strip():
                        last_assistant = text
                elif role == "user":
                    if not text.strip():
                        continue
                    if any(m in text for m in CODEX_PROMPT_SKIP_MARKERS):
                        continue
                    events.append({"kind": "prompt", "text": text, "ts": ts})
                # role == "developer": framework-injected (skills catalog
                # etc.), never real user intent — dropped, same reasoning as
                # the AGENTS.md-marker skip above.
                continue

            if item_type == "custom_tool_call":
                call_id = payload.get("call_id")
                events.append({
                    "kind": "tool",
                    "tool_use_id": call_id,
                    "name": payload.get("name"),
                    "input": payload.get("input"),
                    "response": None,
                    "ts": ts,
                })
                if call_id:
                    open_tools[call_id] = len(events) - 1
                continue

            if item_type == "custom_tool_call_output":
                call_id = payload.get("call_id")
                idx = open_tools.pop(call_id, None) if call_id else None
                if idx is not None:
                    # Full output array, not a coalesced single block — a
                    # tool_result commonly carries a status wrapper block
                    # plus the real content in a second block; picking only
                    # the first would drop the actual output.
                    events[idx]["response"] = payload.get("output")
                continue

            # "reasoning" and anything else: not user-visible content,
            # dropped — same choice the live watcher schema makes.

    prompts = sum(1 for e in events if e["kind"] == "prompt")
    tools = sum(1 for e in events if e["kind"] == "tool")
    if prompts == 0 and tools == 0:
        return None

    return {
        "session_id": session_id,
        "source_file": str(jsonl_path),
        "platform_source": "codex",
        "cwd": cwd,
        "project": resolve_project_name(cwd),
        "started_at": started_at,
        "ended_at": ended_at,
        "last_assistant_message": last_assistant,
        "counts": {"prompts": prompts, "tools": tools},
        "events": events,
    }


def extract_codex(force: bool, project_filter: str | None) -> None:
    if not CODEX_SESSIONS_ROOT.is_dir():
        print(f"codex: no sessions directory at {CODEX_SESSIONS_ROOT}, skipping")
        return

    CODEX_SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    transcripts = sorted(CODEX_SESSIONS_ROOT.glob("**/*.jsonl"))
    written = skipped = 0
    for jsonl in tqdm(transcripts, desc="codex", unit="session"):
        out_path = CODEX_SESSIONS_DIR / f"{jsonl.stem}.json"
        if out_path.exists() and not force:
            skipped += 1
            continue
        session = extract_codex_session(jsonl)
        if session is None:
            skipped += 1
            continue
        if project_filter and project_filter not in (session["project"] or ""):
            skipped += 1
            continue
        out_path.write_text(
            json.dumps(session, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        written += 1
    print(f"codex: wrote {written} session(s), skipped {skipped}, into {CODEX_SESSIONS_DIR}")


# --------------------------------------------------------------------------
# Phase 2: ingest
# --------------------------------------------------------------------------

def resolve_worker_port(cli_port: int | None) -> int:
    if cli_port:
        return cli_port
    env = os.environ.get("CLAUDE_MEM_WORKER_PORT")
    if env and env.isdigit():
        return int(env)
    try:
        settings = json.loads(CLAUDE_MEM_SETTINGS.read_text())
        port = settings.get("CLAUDE_MEM_WORKER_PORT")
        if port:
            return int(port)
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    return DEFAULT_WORKER_PORT


def _truncate(value: Any, cap: int) -> Any:
    if value is None:
        return None
    s = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(s) <= cap:
        return value
    return s[:cap] + f"\n…[truncated {len(s) - cap} chars by backfill]"


class Manifest:
    """Thread-safe record of already-ingested sessions (resume support)."""

    def __init__(self, path: Path):
        self._path = path
        self._lock = threading.Lock()
        try:
            self._done: dict[str, Any] = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            self._done = {}

    def is_done(self, session_id: str) -> bool:
        return session_id in self._done

    def mark(self, session_id: str, stats: dict) -> None:
        with self._lock:
            self._done[session_id] = stats
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._done, indent=1))


def _epoch_ms(ts: Any) -> int | None:
    """Parse an event's ISO-8601 (or epoch-ms) timestamp to epoch milliseconds,
    so backfilled memory carries the original event time rather than the
    ingestion time the worker would otherwise stamp it with."""
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        return int(ts)
    if isinstance(ts, str):
        try:
            import datetime as _dt
            iso = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
            return int(_dt.datetime.fromisoformat(iso).timestamp() * 1000)
        except ValueError:
            return None
    return None


def replay_session(
    client: httpx.Client,
    base_url: str,
    session: dict,
    response_cap: int,
    throttle: float,
) -> dict:
    """Replay one session through the worker in live-hook order."""
    sid = session["session_id"]
    project = session["project"]
    cwd = session["cwd"] or f"/backfill/{project}"
    platform_source = session.get("platform_source") or PLATFORM_SOURCE
    stats = {"prompts": 0, "observations": 0, "skipped": 0}

    def post(route: str, payload: dict) -> dict:
        # The worker's zod schemas treat null and absent differently — optional
        # string fields reject null — so drop empty fields entirely.
        payload = {k: v for k, v in payload.items() if v is not None}
        last_error: Exception | None = None
        for attempt in range(4):
            if attempt:
                time.sleep(0.25 * attempt)
            resp = client.post(base_url + route, json=payload)
            if resp.status_code < 400:
                return resp.json()
            # Rare (~1-2%) concurrency-triggered body-parse corruption under
            # high parallel load (confirmed: identical payload always succeeds
            # sent alone) — retry rather than fail the session. Safe to retry:
            # the worker dedupes observations by content_hash, so a request
            # that actually landed before a apparent-failure can't double-store.
            last_error = RuntimeError(f"{route} -> HTTP {resp.status_code}: {resp.text[:300]}")
        raise last_error

    events = session["events"]
    # The worker derives prompt numbering from init calls; make sure one lands
    # before any observation (a transcript can resume mid-conversation).
    if events and events[0]["kind"] != "prompt":
        post("/api/sessions/init", {
            "contentSessionId": sid,
            "project": project,
            "prompt": "[backfill] resumed session",
            "platformSource": platform_source,
        })
        stats["prompts"] += 1

    for event in events:
        occurred_at_epoch = _epoch_ms(event.get("ts"))
        if event["kind"] == "prompt":
            post("/api/sessions/init", {
                "contentSessionId": sid,
                "project": project,
                "prompt": event["text"][:MAX_PROMPT_CHARS],
                "platformSource": platform_source,
            })
            stats["prompts"] += 1
        else:
            result = post("/api/sessions/observations", {
                "contentSessionId": sid,
                "platformSource": platform_source,
                "tool_name": event["name"],
                "tool_input": event["input"],
                "tool_response": _truncate(event["response"], response_cap),
                "cwd": cwd,
                "toolUseId": event.get("tool_use_id"),
                "occurredAtEpoch": occurred_at_epoch,
            })
            if result.get("status") == "skipped":
                stats["skipped"] += 1
            else:
                stats["observations"] += 1
        if throttle:
            time.sleep(throttle)

    post("/api/sessions/summarize", {
        "contentSessionId": sid,
        "last_assistant_message": session.get("last_assistant_message") or "",
        "platformSource": platform_source,
        "occurredAtEpoch": _epoch_ms(session.get("ended_at")),
    })
    return stats


def load_extracted_sessions(project_filter: str | None) -> list[dict]:
    sessions = []
    paths = (
        list(DATA_DIR.glob("*/*.json"))
        + list(CURSOR_SESSIONS_DIR.glob("*.json"))
        + list(CODEX_SESSIONS_DIR.glob("*.json"))
    )
    for path in sorted(paths):
        try:
            session = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if project_filter and project_filter not in (session.get("project") or ""):
            continue
        sessions.append(session)
    # Oldest first so the memory timeline lands in chronological order.
    sessions.sort(key=lambda s: s.get("ended_at") or "")
    return sessions


def cmd_ingest(args: argparse.Namespace) -> None:
    port = resolve_worker_port(args.port)
    base_url = f"http://127.0.0.1:{port}"

    try:
        ready = httpx.get(base_url + "/api/readiness", timeout=5)
        ready.raise_for_status()
    except httpx.HTTPError as err:
        sys.exit(
            f"claude-mem worker not ready at {base_url} ({err}). "
            "Start it (e.g. open a Claude Code session) and retry."
        )

    sessions = load_extracted_sessions(args.project)
    manifest = Manifest(MANIFEST_PATH)
    pending = [s for s in sessions if not manifest.is_done(s["session_id"])]
    if args.limit:
        pending = pending[: args.limit]

    total_events = sum(
        s["counts"]["prompts"] + s["counts"]["tools"] for s in pending
    )
    print(
        f"ingest: {len(pending)} session(s) pending "
        f"({len(sessions) - len(pending) if not args.limit else '?'} already done), "
        f"~{total_events} events, worker at {base_url}"
    )
    if args.dry_run:
        for s in pending:
            c = s["counts"]
            print(f"  would ingest {s['session_id']}  project={s['project']}  "
                  f"prompts={c['prompts']} tools={c['tools']}")
        return
    if not pending:
        return

    bar = tqdm(total=len(pending), desc="ingest", unit="session")
    done = failed = 0
    queue_lock = threading.Lock()

    def wait_for_queue(client: httpx.Client, max_depth: int, timeout: float = 180) -> None:
        # Submitting a session's events (fast HTTP POSTs) is decoupled from the
        # worker actually compressing them (slow, one Claude CLI subprocess per
        # session) — /api/sessions/observations returns {"status":"queued"}
        # immediately, before any compression happens. Without this gate,
        # --workers only throttles how many threads are POSTing, not how many
        # sessions the worker is actually processing — the client races ahead
        # of the server and piles up concurrent generator spawns that never
        # finish. Serialize on a lock so only one thread polls at a time.
        with queue_lock:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    status = client.get(base_url + "/api/processing-status", timeout=10).json()
                except httpx.HTTPError:
                    return
                if status.get("queueDepth", 0) <= max_depth:
                    return
                time.sleep(2)

    def worker(session: dict) -> tuple[str, dict]:
        with httpx.Client(timeout=60) as client:
            wait_for_queue(client, args.max_queue_depth)
            stats = replay_session(
                client, base_url, session, args.response_cap, args.throttle
            )
            # A session is only "done" once the worker has actually drained
            # what we just submitted — not merely once our POSTs returned 200.
            # Without this, the manifest (and the progress bar) mark a session
            # complete the instant HTTP submission finishes, which is exactly
            # the false signal that caused sessions to be marked done while
            # nothing had actually been compressed into memory.
            wait_for_queue(client, max_depth=1)
        return session["session_id"], stats

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, s): s for s in pending}
        for future in as_completed(futures):
            session = futures[future]
            try:
                sid, stats = future.result()
                manifest.mark(sid, {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **stats})
                done += 1
            except Exception as err:  # noqa: BLE001 — keep batch going
                failed += 1
                tqdm.write(f"FAILED {session['session_id']}: {err}")
            bar.update(1)
            bar.set_postfix(ok=done, failed=failed)
    bar.close()
    print(f"ingest: {done} ok, {failed} failed. "
          "Compression runs async in the worker — watch the viewer or "
          "/api/processing-status for completion.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract", help="parse raw transcripts into data/")
    p_extract.add_argument("--claude-dir", default=str(CLAUDE_PROJECTS_DIR))
    p_extract.add_argument("--project", help="substring filter on project dir name")
    p_extract.add_argument("--force", action="store_true", help="re-extract existing files")

    p_ingest = sub.add_parser("ingest", help="replay extracted sessions into claude-mem")
    p_run = sub.add_parser("run", help="extract then ingest")
    for p in (p_ingest, p_run):
        p.add_argument("--port", type=int, help="worker port (default: settings/env)")
        p.add_argument("--project", help="substring filter on project name")
        # Default 1: submitting a session's events is fast HTTP, but compressing
        # it is one slow Claude CLI subprocess on the worker. Raising --workers
        # only adds more concurrent generator spawns queued server-side — see
        # wait_for_capacity() in cmd_ingest — and is not recommended without
        # also raising --max-queue-depth carefully.
        p.add_argument("--workers", type=int, default=1, help="parallel sessions")
        p.add_argument("--limit", type=int, help="max sessions this run")
        p.add_argument("--throttle", type=float, default=0.02,
                       help="seconds between requests within a session")
        p.add_argument("--response-cap", type=int, default=48_000,
                       help="max chars of tool_response sent per observation")
        p.add_argument("--max-queue-depth", type=int, default=10,
                       help="pause starting new sessions until the worker's "
                            "/api/processing-status queueDepth drops to this")
        p.add_argument("--dry-run", action="store_true")
    for attr in ("claude_dir", "force"):
        p_run.add_argument(f"--{attr.replace('_', '-')}",
                           **({"default": str(CLAUDE_PROJECTS_DIR)} if attr == "claude_dir"
                              else {"action": "store_true"}))

    args = parser.parse_args()
    if args.command in ("extract", "run"):
        cmd_extract(args)
    if args.command in ("ingest", "run"):
        cmd_ingest(args)


if __name__ == "__main__":
    main()
