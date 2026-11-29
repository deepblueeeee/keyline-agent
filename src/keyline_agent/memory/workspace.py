"""Store workspace memory as a private Markdown file with guarded local edits."""

from __future__ import annotations

import fcntl
import os
import re
import stat
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from hashlib import sha256
from pathlib import Path

from keyline_agent.config.paths import workspace_memory_root
from keyline_agent.context.budget import Utf8TokenEstimator
from keyline_agent.errors import KeylineError

MEMORY_TOKEN_LIMIT = 4096
_ESTIMATOR = Utf8TokenEstimator()
_CREDENTIAL = re.compile(
    r"\bsecret_[a-zA-Z0-9_-]{32}(?![a-zA-Z0-9_-])"
    r"|\bsk-(?:[a-zA-Z0-9_-]{16,})\b"
    r"|\b(?:gh[pousr]_[a-zA-Z0-9]{20,}|github_pat_[a-zA-Z0-9_]{20,})\b"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?im:^[ \t]*(?:[\w-]*api[_-]?key|[\w-]*password|[\w-]*access[_-]?token)"
    r"[ \t]*[:=][ \t]*(?![ \t]*[<$({])[\x22']?[^\s\x22']+)"
)
_OPEN_PRIVATE = os.O_NOFOLLOW | os.O_NONBLOCK


class WorkspaceMemoryError(KeylineError):
    """A workspace memory operation could not be performed safely."""


def memory_revision(content: str) -> str:
    return sha256(content.encode("utf-8")).hexdigest()


def memory_available(workspace: Path) -> bool:
    return not workspace_memory_root().is_relative_to(workspace.expanduser().resolve())


def _validate_content(content: str) -> None:
    if _CREDENTIAL.search(content):
        raise WorkspaceMemoryError(
            "Workspace memory cannot contain credentials or Secret handles. "
            "Record the variable name or setup requirement without its value."
        )


def _private_directory(path: Path, *, create: bool, mode_mask: int = 0o077) -> None:
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & mode_mask:
        raise WorkspaceMemoryError("Workspace memory directory is not private and user-owned")


def _check_file(descriptor: int) -> None:
    info = os.fstat(descriptor)
    if (
        not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
        or info.st_uid != os.getuid() or info.st_mode & 0o077
    ):
        raise WorkspaceMemoryError("Workspace memory requires private, user-owned regular files")


def _replace(path: Path, content: str) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=".memory-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary)


def _read_file(path: Path) -> str:
    try:
        descriptor = os.open(path, os.O_RDONLY | _OPEN_PRIVATE)
    except FileNotFoundError:
        return ""
    with os.fdopen(descriptor, encoding="utf-8", newline="") as stream:
        _check_file(stream.fileno())
        return stream.read()


@contextmanager
def _locked(workspace: Path, *, write: bool) -> Iterator[tuple[Path, str]]:
    try:
        root = workspace_memory_root()
        workspace = workspace.expanduser().resolve()
        if root.is_relative_to(workspace):
            raise WorkspaceMemoryError("Configure KEYLINE_HOME outside the workspace to use memory")
        directory = root / sha256(os.fsencode(workspace)).hexdigest()
        path = directory / "memory.md"
        with ExitStack() as stack:
            if write:
                root.parent.parent.mkdir(parents=True, exist_ok=True)
            try:
                _private_directory(root.parent, create=write, mode_mask=0o022)
                _private_directory(root, create=write)
                _private_directory(directory, create=write)
            except FileNotFoundError:
                if write:
                    raise
                current = ""
            else:
                flags = (os.O_RDWR | os.O_CREAT) if write else os.O_RDONLY
                try:
                    descriptor = os.open(directory / ".lock", flags | _OPEN_PRIVATE, 0o600)
                except FileNotFoundError:
                    if write:
                        raise
                else:
                    lock = stack.enter_context(os.fdopen(descriptor, "rb"))
                    _check_file(lock.fileno())
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX if write else fcntl.LOCK_SH)
                current = _read_file(path)
            yield path, current
    except (OSError, UnicodeError, RuntimeError):
        raise WorkspaceMemoryError("Could not access or save workspace memory safely") from None


def read_memory(workspace: Path) -> str:
    with _locked(workspace, write=False) as (_, current):
        _validate_content(current)
        return current


def _validate_capacity(content: str) -> None:
    tokens = _ESTIMATOR.estimate_text(content)
    if tokens > MEMORY_TOKEN_LIMIT:
        raise WorkspaceMemoryError(
            f"Workspace memory would use {tokens} estimated tokens (limit {MEMORY_TOKEN_LIMIT}). "
            "Consolidate or remove outdated entries."
        )


def snapshot_memory(workspace: Path) -> str:
    """Read live memory for model context, enforcing the snapshot capacity."""
    content = read_memory(workspace)
    _validate_capacity(content)
    return content


def _save(path: Path, updated: str) -> str:
    _validate_content(updated)
    _validate_capacity(updated)
    _replace(path, updated)
    return memory_revision(updated)


def append_memory(workspace: Path, content: str) -> str:
    if not content.strip():
        raise WorkspaceMemoryError("content must contain a memory entry")
    with _locked(workspace, write=True) as (path, current):
        trailing = len(current) - len(current.rstrip("\n"))
        separator = "\n" * max(0, 2 - trailing) if current else ""
        return _save(path, current + separator + content.strip() + "\n")


def edit_memory(
    workspace: Path, old_text: str, new_text: str, *, expected_revision: str | None = None,
) -> str:
    if not old_text or old_text == new_text:
        raise WorkspaceMemoryError("old_text must be non-empty and differ from new_text")
    with _locked(workspace, write=True) as (path, current):
        if expected_revision is not None and memory_revision(current) != expected_revision:
            raise WorkspaceMemoryError("Memory revision changed. Read the latest memory and retry.")
        offset = current.find(old_text)
        if offset < 0 or current.find(old_text, offset + 1) >= 0:
            raise WorkspaceMemoryError(
                "old_text must match exactly once in live memory. Read memory and adjust the edit."
            )
        return _save(path, current[:offset] + new_text + current[offset + len(old_text):])
