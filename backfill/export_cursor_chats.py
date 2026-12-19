#!/usr/bin/env python3
"""
Export Cursor chat history from local storage.

Sources (schema may change between Cursor versions; we try all known layouts):
  - cursorDiskKV value blobs (legacy inline conversation)
  - cursorDiskKV composerData:{id} + bubbleId:{id}:{bubbleId}
  - ItemTable composer.composerHeaders (metadata for sessions missing body)
  - ~/.cursor/projects/*/agent-transcripts/*/*.jsonl
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterator

MANIFEST_VERSION = 2
GLOBAL_DB = Path.home() / "Library/Application Support/Cursor/User/globalStorage/state.vscdb"
AGENT_TRANSCRIPT_ROOT = Path.home() / ".cursor/projects"

BUBBLE_ROLE = {1: "user", 2: "assistant"}


def parse_json_value(raw: Any) -> Any | None:
    if raw is None:
        return None
    try:
        if isinstance(raw, bytes):
            text = raw.decode("utf-8")
        elif isinstance(raw, str):
            text = raw
        else:
            return None
        return json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return None


def ts_to_str(ts: int | float, readable: bool = False) -> str:
    ts = float(ts) / 1000
    fmt = "%Y-%m-%d %H:%M:%S" if readable else "%Y%m%d-%H%M%S"
    return datetime.datetime.fromtimestamp(ts).strftime(fmt)


def slugify(text: str, max_len: int = 60) -> str:
    text = re.sub(r"[^\w\s-]", "", text or "").strip().lower()
    text = re.sub(r"[-\s]+", "-", text).strip("-")
    return (text[:max_len] or "untitled").rstrip("-")


def extract_message_text(message: dict[str, Any]) -> str:
    """Best-effort text from agent-transcript or similar message objects."""
    if not isinstance(message, dict):
        return ""
    if isinstance(message.get("text"), str):
        return message["text"]
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("text"), str):
                    parts.append(item["text"])
        return "\n".join(parts)
    return ""


def block_to_markdown(block: dict[str, Any]) -> str:
    lines: list[str] = []
    role = block.get("role")
    if role:
        lines.append(f"**{role}**")
    context = block.get("context")
    if isinstance(context, dict):
        for file_selection in context.get("fileSelections", []):
            uri = file_selection.get("uri") if isinstance(file_selection, dict) else None
            if isinstance(uri, dict) and uri.get("fsPath"):
                lines.append(uri["fsPath"])
        for selection in context.get("selections", []):
            if not isinstance(selection, dict):
                continue
            uri = selection.get("uri")
            if isinstance(uri, dict) and uri.get("fsPath"):
                lines.append(uri["fsPath"])
            if selection.get("text"):
                lines.append(f"\n{selection['text']}\n")
    text = block.get("text")
    if isinstance(text, str) and text:
        lines.append(text)
    return "\n".join(lines)


def bubble_to_block(bubble: dict[str, Any]) -> dict[str, Any]:
    role = BUBBLE_ROLE.get(bubble.get("type"), "unknown")
    return {"role": role, "text": bubble.get("text") or "", "bubbleId": bubble.get("bubbleId")}


class CursorExporter:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.composer_dir = output_dir / "composer"
        self.legacy_dir = output_dir / "legacy"
        self.agent_dir = output_dir / "agent"
        self.manifest_path = output_dir / "manifest.json"
        self.exported_composer_ids: set[str] = set()
        self.manifest_entries: list[dict[str, Any]] = []
        self.stats = {
            "composer_full": 0,
            "composer_metadata_only": 0,
            "legacy_orphan": 0,
            "agent_transcripts": 0,
            "skipped_duplicate": 0,
        }

    def run(self) -> None:
        for d in (self.output_dir, self.composer_dir, self.legacy_dir, self.agent_dir):
            d.mkdir(parents=True, exist_ok=True)

        if GLOBAL_DB.exists():
            self._export_from_db(GLOBAL_DB)
        else:
            print(f"Warning: database not found at {GLOBAL_DB}")

        self._export_agent_transcripts()
        self._write_manifest()
        self._print_summary()

    def _export_from_db(self, db_path: Path) -> None:
        conn = sqlite3.connect(db_path)
        try:
            self._export_composer_sessions(conn)
            self._export_legacy_value_blobs(conn)
            self._export_header_stubs(conn)
        finally:
            conn.close()

    def _load_bubble(self, conn: sqlite3.Connection, composer_id: str, bubble_id: str) -> dict[str, Any] | None:
        key = f"bubbleId:{composer_id}:{bubble_id}"
        row = conn.execute("SELECT value FROM cursorDiskKV WHERE key = ?", (key,)).fetchone()
        if not row or row[0] is None:
            return None
        obj = parse_json_value(row[0])
        return obj if isinstance(obj, dict) else None

    def _messages_from_composer(self, conn: sqlite3.Connection, composer_id: str, data: dict[str, Any]) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []

        conversation = data.get("conversation")
        if isinstance(conversation, list) and conversation:
            for block in conversation:
                if isinstance(block, dict):
                    messages.append(block)
            return messages

        headers = data.get("fullConversationHeadersOnly")
        if isinstance(headers, list) and headers:
            for header in headers:
                if not isinstance(header, dict):
                    continue
                bubble_id = header.get("bubbleId")
                if not bubble_id:
                    continue
                bubble = self._load_bubble(conn, composer_id, bubble_id)
                if bubble:
                    messages.append(bubble_to_block(bubble))
                else:
                    messages.append(
                        {
                            "role": BUBBLE_ROLE.get(header.get("type"), "unknown"),
                            "text": "",
                            "bubbleId": bubble_id,
                            "missing": True,
                        }
                    )
            return messages

        return messages

    def _export_composer_sessions(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute(
            "SELECT key, value FROM cursorDiskKV WHERE key LIKE 'composerData:%'"
        ).fetchall()

        for key, raw in rows:
            if not key or raw is None:
                continue
            composer_id = key.split(":", 1)[1]
            if composer_id in self.exported_composer_ids:
                self.stats["skipped_duplicate"] += 1
                continue

            data = parse_json_value(raw)
            if not isinstance(data, dict):
                continue

            messages = self._messages_from_composer(conn, composer_id, data)
            name = data.get("name") if isinstance(data.get("name"), str) else ""
            created_at = data.get("createdAt") or data.get("lastUpdatedAt")

            if messages:
                self._write_composer_export(
                    composer_id=composer_id,
                    name=name,
                    created_at=created_at,
                    messages=messages,
                    raw=data,
                    metadata_only=False,
                )
                self.stats["composer_full"] += 1
            elif created_at is not None:
                self._write_composer_export(
                    composer_id=composer_id,
                    name=name,
                    created_at=created_at,
                    messages=[],
                    raw=data,
                    metadata_only=True,
                )
                self.stats["composer_metadata_only"] += 1

    def _export_legacy_value_blobs(self, conn: sqlite3.Connection) -> None:
        for (raw,) in conn.execute("SELECT value FROM cursorDiskKV"):
            data = parse_json_value(raw)
            if not isinstance(data, dict):
                continue

            conversation = data.get("conversation")
            created_at = data.get("createdAt")
            if not isinstance(conversation, list) or not conversation or created_at is None:
                continue

            composer_id = data.get("composerId")
            if isinstance(composer_id, str) and composer_id in self.exported_composer_ids:
                self.stats["skipped_duplicate"] += 1
                continue

            if isinstance(composer_id, str):
                self._write_composer_export(
                    composer_id=composer_id,
                    name=data.get("name", "") if isinstance(data.get("name"), str) else "",
                    created_at=created_at,
                    messages=conversation,
                    raw=data,
                    metadata_only=False,
                )
                self.exported_composer_ids.add(composer_id)
                self.stats["composer_full"] += 1
                continue

            self._write_legacy_export(data, created_at, conversation)

    def _export_header_stubs(self, conn: sqlite3.Connection) -> None:
        row = conn.execute(
            "SELECT value FROM ItemTable WHERE key = 'composer.composerHeaders'"
        ).fetchone()
        if not row or row[0] is None:
            return

        headers_doc = parse_json_value(row[0])
        if not isinstance(headers_doc, dict):
            return

        composers = headers_doc.get("allComposers")
        if not isinstance(composers, list):
            return

        for header in composers:
            if not isinstance(header, dict):
                continue
            composer_id = header.get("composerId")
            if not isinstance(composer_id, str) or composer_id in self.exported_composer_ids:
                continue

            created_at = header.get("createdAt") or header.get("lastUpdatedAt")
            if created_at is None:
                continue

            name = header.get("name") if isinstance(header.get("name"), str) else ""
            self._write_composer_export(
                composer_id=composer_id,
                name=name,
                created_at=created_at,
                messages=[],
                raw=header,
                metadata_only=True,
            )
            self.stats["composer_metadata_only"] += 1

    def _write_composer_export(
        self,
        *,
        composer_id: str,
        name: str,
        created_at: Any,
        messages: list[dict[str, Any]],
        raw: dict[str, Any],
        metadata_only: bool,
    ) -> None:
        self.exported_composer_ids.add(composer_id)
        ts_label = ts_to_str(created_at) if isinstance(created_at, (int, float)) else "unknown"
        base = self.composer_dir / composer_id
        payload = {
            "source": "composer",
            "composerId": composer_id,
            "name": name,
            "createdAt": created_at,
            "createdAtLabel": ts_label,
            "metadataOnly": metadata_only,
            "messageCount": len(messages),
            "messages": messages,
            "raw": raw,
        }

        json_path = base.with_suffix(".json")
        md_path = base.with_suffix(".md")
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        with md_path.open("w", encoding="utf-8") as f:
            f.write(f"# {name or composer_id}\n\n")
            f.write(f"- **Composer ID:** `{composer_id}`\n")
            if isinstance(created_at, (int, float)):
                f.write(f"- **Created:** {ts_to_str(created_at, readable=True)}\n")
            if metadata_only:
                f.write("- **Note:** metadata only (messages stored elsewhere or empty session)\n")
            for block in messages:
                f.write("\n\n---\n\n")
                f.write(block_to_markdown(block))

        self.manifest_entries.append(
            {
                "source": "composer",
                "id": composer_id,
                "name": name,
                "createdAt": created_at,
                "json": str(json_path.relative_to(self.output_dir)),
                "md": str(md_path.relative_to(self.output_dir)),
                "metadataOnly": metadata_only,
                "messageCount": len(messages),
            }
        )

    def _write_legacy_export(
        self, data: dict[str, Any], created_at: Any, conversation: list[dict[str, Any]]
    ) -> None:
        name = data.get("name", "") if isinstance(data.get("name"), str) else ""
        ts_label = ts_to_str(created_at)
        digest = hashlib.sha1(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()[:8]
        stem = f"{ts_label}-{digest}"
        base = self.legacy_dir / stem
        payload = {
            "source": "legacy",
            "name": name,
            "createdAt": created_at,
            "createdAtLabel": ts_label,
            "messageCount": len(conversation),
            "messages": conversation,
            "raw": data,
        }

        json_path = base.with_suffix(".json")
        md_path = base.with_suffix(".md")
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        with md_path.open("w", encoding="utf-8") as f:
            f.write(f"# {name}\n\n")
            for block in conversation:
                f.write("\n\n---\n\n")
                if isinstance(block, dict):
                    f.write(block_to_markdown(block))

        self.stats["legacy_orphan"] += 1
        self.manifest_entries.append(
            {
                "source": "legacy",
                "id": stem,
                "name": name,
                "createdAt": created_at,
                "json": str(json_path.relative_to(self.output_dir)),
                "md": str(md_path.relative_to(self.output_dir)),
                "messageCount": len(conversation),
            }
        )

    def _export_agent_transcripts(self) -> None:
        if not AGENT_TRANSCRIPT_ROOT.exists():
            return

        for jsonl_path in sorted(AGENT_TRANSCRIPT_ROOT.glob("**/agent-transcripts/**/*.jsonl")):
            # .../projects/<project>/agent-transcripts/<id>/<id>.jsonl
            # .../agent-transcripts/<id>/subagents/<subid>.jsonl
            parts = jsonl_path.parts
            try:
                at_idx = parts.index("agent-transcripts")
            except ValueError:
                continue
            project_slug = parts[at_idx - 1]
            rel_under_at = Path(*parts[at_idx + 1 :])
            transcript_id = rel_under_at.with_suffix("").as_posix().replace("/", "__")
            out_dir = self.agent_dir / project_slug
            out_dir.mkdir(parents=True, exist_ok=True)

            messages: list[dict[str, Any]] = []
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                role = row.get("role", "unknown")
                text = extract_message_text(row.get("message", {}))
                messages.append({"role": role, "text": text})

            payload = {
                "source": "agent_transcript",
                "project": project_slug,
                "transcriptId": transcript_id,
                "messageCount": len(messages),
                "messages": messages,
                "sourcePath": str(jsonl_path),
            }

            base = out_dir / transcript_id
            json_path = base.with_suffix(".json")
            md_path = base.with_suffix(".md")
            json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

            with md_path.open("w", encoding="utf-8") as f:
                f.write(f"# Agent transcript `{transcript_id}`\n\n")
                f.write(f"- **Project:** `{project_slug}`\n")
                f.write(f"- **Source:** `{jsonl_path}`\n")
                for block in messages:
                    f.write("\n\n---\n\n")
                    f.write(block_to_markdown(block))

            self.stats["agent_transcripts"] += 1
            self.manifest_entries.append(
                {
                    "source": "agent_transcript",
                    "id": transcript_id,
                    "project": project_slug,
                    "json": str(json_path.relative_to(self.output_dir)),
                    "md": str(md_path.relative_to(self.output_dir)),
                    "messageCount": len(messages),
                    "sourcePath": str(jsonl_path),
                }
            )

    def _write_manifest(self) -> None:
        manifest = {
            "version": MANIFEST_VERSION,
            "exportedAt": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "outputDir": str(self.output_dir),
            "stats": self.stats,
            "entries": sorted(
                self.manifest_entries,
                key=lambda e: (e.get("source", ""), str(e.get("createdAt", "")), e.get("id", "")),
            ),
        }
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _print_summary(self) -> None:
        print(f"Output: {self.output_dir}")
        print(f"  Composer (with messages): {self.stats['composer_full']}")
        print(f"  Composer (metadata only): {self.stats['composer_metadata_only']}")
        print(f"  Legacy orphans:           {self.stats['legacy_orphan']}")
        print(f"  Agent transcripts:      {self.stats['agent_transcripts']}")
        print(f"  Skipped duplicates:       {self.stats['skipped_duplicate']}")
        print(f"  Manifest:               {self.manifest_path}")


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "cursor_export"


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print("Usage: python export_cursor_chats.py [output_directory]")
        print(f"  Default output directory: {DEFAULT_OUTPUT_DIR}")
        return
    output_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT_DIR
    print(f"Exporting Cursor conversations to {output_dir}")
    CursorExporter(output_dir).run()


if __name__ == "__main__":
    main()
