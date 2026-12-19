# Maintaining the pinned claude-mem fork

The first stable tag is `13.14.0-dean.1`. Its upstream base is `4702c337d`, two commits after `v13.14.0`. Claude Code and Codex resolve their plugin cache directories using 13.14.0. The annotated Git tag and the commit recorded in `~/.claude-mem/releases/active.json` identify the custom runtime.

## Branches

- `origin` is the personal fork. `upstream` is the original project. Keep local and fork `main` aligned with upstream through fast-forward updates.
- Start each `feat/<topic>`, `fix/<topic>` or `upgrade/<version>` from `dean/stable`. Test changes there, then merge into stable and publish a fresh numbered tag. Preserve existing release tags.
- For upstream upgrades, merge the selected upstream tag on an upgrade branch. Review schema migrations, the plugin manifests, hook definitions, cache paths, the release script and the local embedding environment before deployment. Changes to these files may require a new pin.

Use a separate worktree for development because the local Codex marketplace references the stable checkout. From the stable checkout, run commands like these with your topic substituted.

```sh
git fetch upstream main
git fetch origin main dean/stable
git worktree add -b feat/topic ../claude-mem-topic dean/stable
```

To advance the mirror, use a clean main worktree, run `git merge --ff-only upstream/main` and then `git push origin main`.

## Customizations

- Chroma compatibility, SQLite foreign-key fixes and historical timestamps support legacy imports. The backfill utilities and dashboard live under backfill/. Private exports stay in the ignored data directory.
- The SQLite queue batches local Qwen memory generation across chats and limits concurrent inference. The worker uses the OpenRouter-compatible transport pointed at local Ollama.
- [Qdrant migration and search](qdrant-migration.md) covers MiniLM embedding, field-level indexing, replay, verification and the separate read-only connector. Credentials, SQLite, models and the ChatGPT Site are managed separately.

## Build and release

The build requires the repository's Node dependencies, Bun and Python 3.10 or newer on macOS. Run `python3 scripts/dean-release.py build` on the topic branch. Review and commit the generated plugin artifacts with the release. Run the TypeScript check, test Claude Code and Codex hooks, and check semantic retrieval with project and platform filters. After merging into stable, tag the tested commit and push the branch and tag together. For example, the next revision after the baseline would use these commands.

```sh
git tag -a 13.14.0-dean.2 -m "Pinned 13.14.0 runtime revision 2"
git push --atomic origin dean/stable refs/tags/13.14.0-dean.2
```

## Install, verify and roll back

The deploy command reads committed artifacts from the named tag. It targets existing 13.14.0 Claude Code, Codex and Claude marketplace installations with a configured worker, Ollama, Qdrant and the MiniLM Python environment. It snapshots the three runtime directories' managed files, updates them, restarts the shared worker and checks readiness and semantic search. A failed deployment restores the previous snapshot. Run these commands from the repository root for the baseline.

```sh
python3 scripts/dean-release.py deploy 13.14.0-dean.1
python3 scripts/dean-release.py verify
```

To restore a previous installation, run `python3 scripts/dean-release.py rollback before-XXXXXXXX` with the snapshot name printed during deployment. For a known earlier tagged build, deploy that tag directly. Snapshots cover runtime files and the release receipt only. Back up settings and SQLite separately before schema or provider changes. Verify a fresh write through each client and read it through the private connector.
