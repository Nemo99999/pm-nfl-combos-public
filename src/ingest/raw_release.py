"""Archive raw chain shards to the repo's `raw-data` branch, and restore them.

Raw data is too large for `main`. Each UTC day's shards (transfers, receipts, get_legs, run
log; ~13 MB, already gzipped) are committed as-is to an orphan branch `raw-data`, one commit
per day, under the same paths as in `data/raw/`. GitHub releases would be tidier but cannot be
created from Claude Code sessions, so a branch is used instead.

Clone code only:   git clone --single-branch --branch main <repo>
Run: python -m src.ingest.raw_release upload 2026-10-21 2026-10-27
     python -m src.ingest.raw_release exists 2026-10-21 2026-10-27   # exit 0 if all archived
     python -m src.ingest.raw_release fetch                          # restore into data/raw
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from datetime import date, timedelta
from pathlib import Path

from src.paths import RAW, ROOT

BRANCH = "raw-data"
WORKTREE = ROOT / ".raw-data-worktree"
SUBDIRS = {"transfers": "jsonl.gz", "receipts": "jsonl.gz", "get_legs": "jsonl.gz", "runs": "json"}


def _git(*args: str, cwd: Path = ROOT, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, check=check, capture_output=True, text=True)


def _push(cwd: Path, branch: str = BRANCH) -> None:
    delay = 2
    for attempt in range(5):
        r = _git("push", "-u", "origin", branch, cwd=cwd, check=False)
        if r.returncode == 0:
            return
        if attempt == 4:
            raise RuntimeError(f"git push failed: {r.stderr[-500:]}")
        time.sleep(delay)
        delay *= 2


def _days(first: date, last: date) -> list[str]:
    return [(first + timedelta(i)).isoformat() for i in range((last - first).days + 1)]


def _files(day: str) -> list[Path]:
    return [Path("chain") / s / f"{day}.{ext}" for s, ext in SUBDIRS.items()]


def _remote_files(branch: str = BRANCH) -> set[str]:
    _git("fetch", "-q", "origin", branch, check=False)
    r = _git("ls-tree", "-r", "--name-only", f"origin/{branch}", check=False)
    return set(r.stdout.split()) if r.returncode == 0 else set()


def _worktree(branch: str = BRANCH) -> Path:
    wt = WORKTREE if branch == BRANCH else ROOT / f".{branch}-worktree"
    if not wt.exists():
        has_remote = _git("ls-remote", "--exit-code", "--heads", "origin", branch, check=False)
        if has_remote.returncode == 0:
            _git("fetch", "-q", "origin", branch)
            _git("worktree", "add", "-B", branch, str(wt), f"origin/{branch}")
        else:
            _git("worktree", "add", "--orphan", "-b", branch, str(wt))
    return wt


def archived(first: date, last: date) -> bool:
    have = _remote_files()
    return all(str(f) in have for d in _days(first, last) for f in _files(d))


def upload(first: date, last: date) -> None:
    days = _days(first, last)
    missing = [d for d in days if not (RAW / "chain" / "receipts" / f"{d}.jsonl.gz").exists()]
    if missing:
        raise SystemExit(f"not downloaded yet: {missing}")
    have = _remote_files()
    wt = _worktree()
    for d in days:
        files = _files(d)
        if all(str(f) in have for f in files):
            continue
        for f in files:
            (wt / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(RAW / f, wt / f)
        _git("add", *map(str, files), cwd=wt)
        _git("-c", "user.name=pm-nfl-combos", "-c", "user.email=noreply@users.noreply.github.com",
             "commit", "-q", "-m", f"raw chain shards {d}", cwd=wt)
        _push(wt)
        print(f"archived {d}")


def upload_paths(paths: list[str], message: str, branch: str = BRANCH) -> None:
    """Append files given relative to data/raw (e.g. order-book snapshots) to `branch`.

    Uses git plumbing on a shallow, blob-less fetch, so the branch's existing files are never
    downloaded or checked out (works the same in CI). Retries on a concurrent push.
    """
    env_idx = ROOT / ".git" / f"index-{branch}"
    ident = ["-c", "user.name=pm-nfl-combos", "-c", "user.email=noreply@users.noreply.github.com"]
    for attempt in range(5):
        exists = _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin",
                      f"+refs/heads/{branch}:refs/remotes/origin/{branch}", check=False).returncode == 0
        env = {**os.environ, "GIT_INDEX_FILE": str(env_idx)}
        run = lambda *a, inp=None: subprocess.run(["git", *a], cwd=ROOT, env=env, check=True,
                                                  capture_output=True, text=True, input=inp).stdout.strip()
        if exists:
            run("read-tree", f"origin/{branch}")
            have = set(run("ls-files").split())
        else:
            run("read-tree", "--empty")
            have = set()
        new = [p for p in paths if p not in have]
        if not new:
            return
        for p in new:
            blob = run("hash-object", "-w", str(RAW / p))
            run("update-index", "--add", "--cacheinfo", f"100644,{blob},{p}")
        tree = run("write-tree")
        parent = ["-p", f"origin/{branch}"] if exists else []
        commit = run(*ident, "commit-tree", tree, *parent, "-m", message)
        push = _git("push", "origin", f"{commit}:refs/heads/{branch}", check=False)
        env_idx.unlink(missing_ok=True)
        if push.returncode == 0:
            print(f"archived {len(new)} files to {branch}")
            return
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"git push to {branch} failed: {push.stderr[-500:]}")


def fetch() -> None:
    _git("fetch", "-q", "origin", BRANCH)
    names = _git("ls-tree", "-r", "--name-only", f"origin/{BRANCH}").stdout.split()
    for name in names:
        out = RAW / name
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        blob = subprocess.run(["git", "show", f"origin/{BRANCH}:{name}"], cwd=ROOT, check=True,
                              capture_output=True).stdout
        out.write_bytes(blob)
    print(f"restored {len(names)} files from {BRANCH}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("upload", "exists"):
        p = sub.add_parser(cmd)
        p.add_argument("first", type=date.fromisoformat)
        p.add_argument("last", type=date.fromisoformat)
    sub.add_parser("fetch")
    a = ap.parse_args()
    if a.cmd == "upload":
        upload(a.first, a.last)
    elif a.cmd == "exists":
        raise SystemExit(0 if archived(a.first, a.last) else 1)
    else:
        fetch()


if __name__ == "__main__":
    main()
