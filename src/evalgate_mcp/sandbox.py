"""File access for the server: everything stays inside one results folder.

An agent passes file names, not paths it controls. Every name is resolved against the
results root and rejected if it escapes it (absolute paths, "..", symlinks that point
outside), if it is not a .jsonl file, or if it is too large to load.
"""

from __future__ import annotations

import os
from pathlib import Path

MAX_FILE_BYTES = 20 * 1024 * 1024  # a results file larger than this is refused
MAX_FILES_PER_CALL = 50
MAX_RECORDS_PER_LOG = 5000


class SandboxError(ValueError):
    """A request that would read or write outside the allowed results folder."""


def results_root() -> Path:
    """The folder the server may read (and, unless read-only, append to)."""
    root = Path(os.environ.get("EVALGATE_ROOT", ".")).expanduser().resolve()
    if not root.is_dir():
        raise SandboxError(f"EVALGATE_ROOT is not a folder: {root}")
    return root


def read_only() -> bool:
    return os.environ.get("EVALGATE_READ_ONLY", "").strip().lower() in ("1", "true", "yes")


def resolve(root: Path, name: str, *, must_exist: bool = True) -> Path:
    """Resolve a results file name inside root, or raise SandboxError."""
    if not isinstance(name, str) or not name.strip():
        raise SandboxError("file name is empty")
    if "\x00" in name:
        raise SandboxError("file name contains a null byte")
    raw = Path(name)
    if raw.is_absolute() or raw.drive:
        raise SandboxError(f"use a name relative to the results folder, not an absolute path: {name}")
    if ".." in raw.parts:
        raise SandboxError(f"'..' is not allowed in file names: {name}")
    if raw.suffix != ".jsonl":
        raise SandboxError(f"only .jsonl results files are allowed: {name}")
    path = (root / raw).resolve()
    if path != root and root not in path.parents:
        raise SandboxError(f"{name} points outside the results folder")
    if must_exist:
        if not path.is_file():
            raise SandboxError(f"no such results file: {name}")
        if path.stat().st_size > MAX_FILE_BYTES:
            raise SandboxError(f"{name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
    return path


def resolve_many(root: Path, names: list[str]) -> list[Path]:
    if not names:
        raise SandboxError("give at least one results file")
    if len(names) > MAX_FILES_PER_CALL:
        raise SandboxError(f"at most {MAX_FILES_PER_CALL} files per call")
    return [resolve(root, n) for n in names]


def list_results(root: Path) -> list[Path]:
    """All .jsonl files under root that resolve inside it, sorted."""
    out = []
    for p in sorted(root.rglob("*.jsonl")):
        real = p.resolve()
        if real.is_file() and root in real.parents:
            out.append(p)
    return out
