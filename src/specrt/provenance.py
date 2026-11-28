"""Source provenance: which code produced a run.

Stdlib only, on purpose. `deploy/kaggle/run_notebook.py` loads this file by path before
anything from `specrt` is importable (the package `__init__` needs pydantic-settings,
which a Kaggle image may lack), and the benchmark runner (step 1.8) imports it normally.
Both therefore record the same `source` block in `env.json`.

- `tree_sha256(src)` is a content hash of the source tree. It keys benchmark episodes
  (phases.md step 1.8: `episode_key` includes the hash of `src/`), so a code change gives
  new episode keys and never silently mixes two code versions under one key.
- `source_provenance(root)` adds the git SHA and dirty flag when the code is a git
  checkout, or `SPECRT_GIT_SHA` when it is an upload without `.git`.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def tree_sha256(directory: Path) -> str | None:
    """Content hash of a source tree. CRLF is normalized to LF, so a Windows working
    copy, a zip upload and a git checkout of the same code hash the same.
    `__pycache__` directories are ignored. None if `directory` does not exist."""
    if not directory.is_dir():
        return None
    digest = hashlib.sha256()
    files = (p for p in directory.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for path in sorted(files):
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()


def source_provenance(root: Path = REPO_ROOT) -> dict[str, Any]:
    """Git SHA when the code is a git checkout, else SPECRT_GIT_SHA if set.

    `src_sha256` is always recorded, because uploads to Kaggle often have no .git.
    Compare it with `tree_sha256(Path("src"))` on the machine that uploaded the code.
    """
    info: dict[str, Any] = {"src_sha256": tree_sha256(root / "src")}
    try:
        git = ["git", "-c", "safe.directory=*", "-C", str(root)]
        sha = subprocess.check_output(
            [*git, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            [*git, "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        info.update(git_sha=sha, git_dirty=bool(dirty), git_source="git")
    except (OSError, subprocess.CalledProcessError):
        env_sha = os.environ.get("SPECRT_GIT_SHA")
        info.update(git_sha=env_sha, git_dirty=None, git_source="env" if env_sha else None)
    return info


def provenance_label(info: dict[str, Any]) -> str:
    """The `git_sha` value written on episodes (ADR 0006): the git SHA, or the
    `src_sha256` when there is no git SHA. Empty string if neither is known."""
    sha = info.get("git_sha")
    if sha:
        return str(sha)
    src = info.get("src_sha256")
    return str(src) if src else ""
