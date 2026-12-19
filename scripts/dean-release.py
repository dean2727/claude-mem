"""Build or install a tagged runtime into the existing pinned plugin installations."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home()
STATE = HOME / ".claude-mem/releases"
PIN = "13.14.0"
FILES = (
    "scripts/worker-service.cjs", "scripts/server-service.cjs", "scripts/mcp-server.cjs",
    "scripts/transcript-watcher.cjs", "scripts/context-generator.cjs", "scripts/qdrant-embed.py",
    "sqlite/SessionStore.js", "sqlite/observations/files.js", "ui/viewer-bundle.js",
)
TARGETS = {
    "claude": HOME / ".claude/plugins/cache/thedotmack/claude-mem" / PIN,
    "codex": HOME / ".codex/plugins/cache/claude-mem-local/claude-mem" / PIN,
    "marketplace": HOME / ".claude/plugins/marketplaces/thedotmack/plugin",
}
RECEIPT = STATE / "active.json"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def release(tag):
    if not re.fullmatch(re.escape(PIN) + r"-dean\.[1-9][0-9]*", tag):
        raise ValueError("Expected a release tag for " + PIN)
    commit = git("rev-parse", "--verify", "refs/tags/" + tag + "^{commit}").decode().strip()
    files = {name: git("show", commit + ":plugin/" + name) for name in FILES}
    return {"tag": tag, "commit": commit}, files


def write(path, data, mode=0o600):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as staged:
        staged.write(data)
        os.fchmod(staged.fileno(), mode)
    os.replace(staged.name, path)


def worker(restart=False):
    if restart:
        subprocess.run(["bun", TARGETS["claude"] / FILES[0], "restart"], check=True, timeout=120)
    settings = json.loads((HOME / ".claude-mem/settings.json").read_text())
    port = int(settings.get("CLAUDE_MEM_WORKER_PORT", 37700 + os.getuid() % 100))
    def get(route):
        with urlopen(f"http://127.0.0.1:{port}/api/{route}", timeout=35) as response:
            return json.load(response)
    for attempt in range(15):
        try:
            health = get("health")
            if health["initialized"] and health["mcpReady"]:
                break
        except OSError:
            if not restart:
                raise
        time.sleep(1)
    else:
        raise RuntimeError("Worker failed readiness")
    if health["version"] != PIN or Path(health["workerPath"]).resolve() not in {
        (root / FILES[0]).resolve() for root in TARGETS.values()
    }:
        raise RuntimeError("Unexpected active worker")
    status = get("vector/status?deep=1")
    if status.get("backend") != "qdrant" or status["status"] != "healthy":
        raise RuntimeError("Qdrant probe failed")
    print("Worker", health["pid"], "Qdrant points", status["points"])


def verify(files):
    for root in TARGETS.values():
        for name, content in files.items():
            if (root / name).read_bytes() != content:
                raise RuntimeError(f"Runtime mismatch at {root / name}")


def snapshot():
    folder = Path(tempfile.mkdtemp(prefix="before-", dir=STATE))
    for client, root in TARGETS.items():
        for name in FILES:
            dest = folder / client / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if name == "scripts/qdrant-embed.py" and not (root / name).exists():
                (dest.parent / ".missing-embed").touch()
            else:
                shutil.copy2(root / name, dest)
    if RECEIPT.exists():
        shutil.copy2(RECEIPT, folder / "active.json")
    print("Rollback snapshot", folder.name)
    return folder


def restore(folder):
    if folder.parent != STATE or not folder.name.startswith("before-") or not folder.is_dir():
        raise ValueError("Unknown rollback snapshot")
    for client, root in TARGETS.items():
        for name in FILES:
            saved = folder / client / name
            if name == "scripts/qdrant-embed.py" and (saved.parent / ".missing-embed").exists():
                (root / name).unlink(missing_ok=True)
            else:
                write(root / name, saved.read_bytes(), saved.stat().st_mode & 0o777)
    prior = folder / "active.json"
    if prior.exists():
        write(RECEIPT, prior.read_bytes())
    else:
        RECEIPT.unlink(missing_ok=True)
    worker(restart=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "deploy", "verify", "rollback"])
    parser.add_argument("target", nargs="?")
    args = parser.parse_args()
    if args.action == "build":
        subprocess.run(["node", "scripts/build-hooks.js"], cwd=ROOT, check=True)
        subprocess.run(["bun", "test", "tests/services/sync/qdrant.test.ts",
                        "tests/worker/local-memory-queue.test.ts"], cwd=ROOT, check=True)
        return
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (STATE / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == "rollback":
            if not args.target:
                parser.error("Supply the before-* snapshot name")
            target = STATE / args.target
            if not target.is_dir() or target.parent != STATE or not target.name.startswith("before-"):
                parser.error("Invalid snapshot")
            previous = snapshot()
            try:
                restore(target)
            except BaseException:
                restore(previous)
                raise
            return
        if not args.target and (args.action == "deploy" or not RECEIPT.exists()):
            parser.error("Supply the release tag")
        receipt, files = release(args.target or json.loads(RECEIPT.read_text())["tag"])
        if args.action == "verify":
            if receipt != json.loads(RECEIPT.read_text()):
                raise RuntimeError("Installed commit differs from tag")
            verify(files)
            worker()
        else:
            previous = snapshot()
            try:
                for root in TARGETS.values():
                    for name, content in files.items():
                        dest = root / name
                        write(dest, content, dest.stat().st_mode & 0o777 if dest.exists() else 0o600)
                verify(files)
                worker(restart=True)
                write(RECEIPT, json.dumps(receipt, indent=2).encode())
            except BaseException:
                restore(previous)
                raise
        print(receipt["tag"], receipt["commit"])


if __name__ == "__main__":
    main()
