#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# ///
"""Redact credential-shaped strings from claude-mem's local memory database.

Run this BEFORE pointing Chroma at a hosted index: ChromaSync uploads the
document text (narratives, facts, summary fields) alongside the embeddings, so
anything credential-shaped in memory would land in the cloud index and be hard
to purge afterwards.

Defaults to a dry run that reports match counts per pattern per column and
never prints matched values. Pass --apply to rewrite rows in place (a timestamped
backup of the .db is taken first).

Usage:
    uv run backfill/redact_secrets.py                # survey only
    uv run backfill/redact_secrets.py --apply        # redact in place
"""

from __future__ import annotations

import argparse
import re
import shutil
import sqlite3
import time
from pathlib import Path

DB_PATH = Path.home() / ".claude-mem" / "claude-mem.db"

PLACEHOLDER = "[REDACTED]"

# Deliberately anchored on distinctive credential prefixes plus a couple of
# high-entropy shapes. Generic "long hex" is intentionally NOT included — git
# SHAs, content hashes and IDs are all over this corpus and would be shredded.
PATTERNS: dict[str, re.Pattern[str]] = {
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),
    "anthropic_key": re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]+"),
    "github_pat": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}"),
    "github_fine_grained": re.compile(r"\bgithub_pat_[A-Za-z0-9_]{50,}"),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "slack_token": re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}"),
    "google_api_key": re.compile(r"\bAIza[A-Za-z0-9_\-]{35}\b"),
    "supabase_service_key": re.compile(r"\bsbp_[A-Za-z0-9]{36,}"),
    "openrouter_key": re.compile(r"\bsk-or-v1-[A-Za-z0-9]{32,}"),
    "chroma_key": re.compile(r"\bck-[A-Za-z0-9]{32,}"),
    # `KEY=value` / `KEY: value` where the value is long and high-entropy. Skips
    # obvious placeholders like <your value>, $VAR, ${VAR}, xxx, ***.
    # Case-SENSITIVE on purpose: env vars are uppercase by convention, and a
    # case-insensitive match treats `input_tokenizer = AutoTokenizer...` as a
    # credential because "TOKEN" is a substring of "tokenizer".
    "assigned_secret": re.compile(
        r"\b([A-Z0-9_]*(?:SECRET|PASSWORD|TOKEN|API_?KEY|PRIVATE_?KEY)[A-Z0-9_]*)"
        r"\s*[=:]\s*"
        r"(?!<|\$|\{|xxx|XXX|\*|your|YOUR|placeholder|None|null|\"\")"
        r"([A-Za-z0-9_\-\.\/\+]{16,})"
    ),
}

# (table, [text columns]) — every column ChromaSync can ship as a document.
TARGETS: list[tuple[str, list[str]]] = [
    ("observations", ["title", "subtitle", "text", "narrative", "facts", "concepts"]),
    (
        "session_summaries",
        ["request", "investigated", "learned", "completed", "next_steps", "notes"],
    ),
    ("user_prompts", ["prompt_text"]),
]


def redact(value: str) -> tuple[str, dict[str, int]]:
    hits: dict[str, int] = {}
    out = value
    for name, pattern in PATTERNS.items():
        if name == "assigned_secret":
            # Preserve the variable name; only the value is destroyed.
            out, n = pattern.subn(lambda m: f"{m.group(1)}={PLACEHOLDER}", out)
        else:
            out, n = pattern.subn(PLACEHOLDER, out)
        if n:
            hits[name] = hits.get(name, 0) + n
    return out, hits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="rewrite rows (default: dry run)")
    parser.add_argument("--db", default=str(DB_PATH))
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        raise SystemExit(f"Database not found: {db_path}")

    if args.apply:
        backup = db_path.with_suffix(f".db.pre-redact-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(db_path, backup)
        print(f"Backup: {backup}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    totals: dict[str, int] = {}
    rows_changed = 0

    for table, columns in TARGETS:
        try:
            rows = conn.execute(
                f"SELECT id, {', '.join(columns)} FROM {table}"
            ).fetchall()
        except sqlite3.OperationalError as err:
            print(f"skip {table}: {err}")
            continue

        for row in rows:
            updates: dict[str, str] = {}
            for col in columns:
                original = row[col]
                if not isinstance(original, str) or not original:
                    continue
                cleaned, hits = redact(original)
                if hits:
                    for k, v in hits.items():
                        totals[f"{table}.{col}:{k}"] = totals.get(f"{table}.{col}:{k}", 0) + v
                    updates[col] = cleaned
            if updates:
                rows_changed += 1
                if args.apply:
                    assignments = ", ".join(f"{c} = ?" for c in updates)
                    conn.execute(
                        f"UPDATE {table} SET {assignments} WHERE id = ?",
                        [*updates.values(), row["id"]],
                    )

    if args.apply:
        conn.commit()
    conn.close()

    if not totals:
        print("No credential-shaped strings found.")
        return

    print(f"\n{'APPLIED' if args.apply else 'DRY RUN'} — {rows_changed} row(s) affected")
    for key in sorted(totals):
        print(f"  {key}: {totals[key]}")
    if not args.apply:
        print("\nRe-run with --apply to redact.")


if __name__ == "__main__":
    main()
