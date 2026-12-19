# Qdrant memory index

The pinned worker supports Qdrant through its existing memory hooks, SQLite store,
search API and MCP tools. SQLite remains the source of truth. Ollama still generates
observations and summaries. MiniLM embeds individual fields locally. The remote
database receives both text and vectors, including user prompts and project metadata.
The indexer masks common credential patterns. Review the corpus before a remote
migration because pattern matching cannot detect every secret.

## Configuration

Keep these entries in the private worker settings file, outside the repository.
Use a dedicated empty collection. Give the writer permission to create its collection
and payload indexes. Use a separate read-only database key for the connector.

```json
{
  "CLAUDE_MEM_VECTOR_BACKEND": "qdrant",
  "CLAUDE_MEM_CHROMA_ENABLED": "false",
  "CLAUDE_MEM_QDRANT_URL": "https://your-cluster.cloud.qdrant.io:6333",
  "CLAUDE_MEM_QDRANT_COLLECTION": "cm__claude-mem",
  "CLAUDE_MEM_QDRANT_API_KEY": "<writer key>"
}
```

For local use, bind Qdrant to loopback, enable authentication and set the URL to
`http://127.0.0.1:16333`. On this Mac the local server is stopped after cloud cutover. Its launch agent is saved with the migration backup. The local server configuration,
storage, MiniLM cache, model and Python runtime are in `~/.claude-mem/qdrant`.

## Prepare and migrate

Use a consistent SQLite backup and an optional archived Chroma collection. The
archive schema is `docs(id TEXT PRIMARY KEY, document TEXT, metadata TEXT, vector BLOB)`
with 384 little-endian float32 values per vector. Run from the repository root.
The active worker can continue indexing its original destination during a migration
to a different endpoint. Avoid running two migration processes for the same destination.

```bash
umask 077
dir="$HOME/.claude-mem/qdrant"
mkdir -p "$dir/minilm"
uv venv --python 3.13 "$dir/venv"
uv pip install --python "$dir/venv/bin/python" onnxruntime==1.30.0 numpy==2.5.3 tokenizers==0.23.2
cp "$HOME/.cache/chroma/onnx_models/all-MiniLM-L6-v2/onnx/"{model.onnx,tokenizer.json} "$dir/minilm/"
"$dir/venv/bin/python" scripts/prime-qdrant.py "$dir" "$archive" "$sqlite_backup"
bun scripts/migrate-qdrant.ts "$destination_settings" "$archive"
python3 scripts/verify-qdrant.py "$destination_settings" "$archive"
```

The runtime setup is needed once. Set the three shell variables to private, absolute
file paths. The destination file contains the Qdrant settings above. Priming is optional
and only applies to the matching MiniLM model. Skip priming and omit the final archive
argument from migration and verification for a SQLite-only rebuild.

The importer uses deterministic point IDs and an independent progress file per
endpoint and collection. It advances only after confirmed writes. Rerun it after a
failure, or add `--rebuild` to re-upsert the entire corpus. Rebuilding does not delete
stale records. Cloud-only records are marked `archive_only` and are excluded from
SQLite-backed search. Old fields of existing local records have type `archived_field`
so they cannot overwrite newer content.

## Switch and verify

After verifying coverage, merge the destination settings into `~/.claude-mem/settings.json`
without replacing the chat provider settings. Restart the pinned worker and check it.

```bash
bun plugin/scripts/worker-service.cjs restart
curl -fsS 'http://127.0.0.1:37701/api/vector/status?deep=1'
```

A deep probe tests embedding and semantic search. Check `writeStatus` and `lastWrite`
after a real hook event as well. New rows are replayed on startup and every minute
to cover interrupted writes. The worker can fall back to SQLite keyword search.

For the private Site set `QDRANT_URL`, `QDRANT_COLLECTION` and a secret read-only
`QDRANT_API_KEY`, then redeploy the same owner-only Site. Verify both exact IDs and
literal searches from its tools. The Site retains its previous Chroma read path only
when no Qdrant credentials are configured. A local address is unreachable from Sites.
The Site uses indexed words followed by case-sensitive literal checks. The Mac
worker and direct Python lookup support semantic queries.

To roll back the worker, restore its previous settings and matching plugin files,
then restart it. Keep the SQLite database and archive intact. Restoring an old
settings file cannot restore a discontinued hosted service.
