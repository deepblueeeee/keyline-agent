"""Small, conservative approval policy for explicit-argv commands."""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path

from keyline_agent.config.paths import keyline_home, private_state_roots


class ApprovalMode(StrEnum):
    ALWAYS_ASK = "always_ask"
    DANGEROUS_ONLY = "dangerous_only"
    ALLOW_ALL = "allow_all"


def requires_approval(
    mode: ApprovalMode,
    cwd: Path,
    argv: tuple[str, ...],
    *,
    with_secret: bool = False,
) -> bool:
    """Unknown commands need approval; this heuristic is not a sandbox."""
    if mode is ApprovalMode.ALWAYS_ASK:
        return True
    if mode is ApprovalMode.ALLOW_ALL:
        return False
    if with_secret or not argv:
        return True
    try:
        return not _low_risk_command(cwd.resolve(), argv)
    except (OSError, RuntimeError, ValueError):
        return True


def _workspace_path(cwd: Path, value: str) -> bool:
    path = Path(value)
    if not value or value == "-" or ".." in path.parts:
        return False
    return (cwd / path).resolve().is_relative_to(cwd)


def _workspace_executable(cwd: Path, executable: str) -> bool:
    for directory in os.get_exec_path():
        path = cwd / directory / executable
        if (
            (Path(os.path.abspath(path)).is_relative_to(cwd) or path.resolve().is_relative_to(cwd))
            and path.is_file() and os.access(path, os.X_OK)
        ):
            return True
    return False


def _low_risk_command(cwd: Path, argv: tuple[str, ...]) -> bool:
    if any(
        root.is_relative_to(cwd) or cwd.is_relative_to(root)
        for root in (*private_state_roots(), keyline_home())
    ):
        return False
    executable, *args = argv
    # Git can run workspace-configured helpers even for status and diff.
    if executable not in {"pwd", "ls", "rg", "cat", "wc", "ruff"}:
        return False
    if _workspace_executable(cwd, executable):
        return False
    if executable == "pwd":
        return not args
    if executable == "ruff":
        # Override project settings that can enable file fixes or cache writes.
        return (
            args[:1] == ["check"] and {"--no-fix", "--no-cache"}.issubset(args)
            and all(
                arg in {"-q", "--no-fix", "--no-cache"}
                or (not arg.startswith("-") and _workspace_path(cwd, arg))
                for arg in args[1:]
            )
        )
    positional = []
    flags = []
    options = True
    for arg in args:
        if options and arg == "--":
            options = False
        elif options and arg.startswith("-"):
            flags.append(arg)
        else:
            positional.append(arg)
    if executable in {"ls", "cat", "wc"}:
        allowed_flags = set({"ls": "1AaFdhilpRrt", "cat": "bensv", "wc": "clmw"}[executable])
        return (
            (executable == "ls" or bool(positional))
            and all(len(flag) > 1 and set(flag[1:]) <= allowed_flags for flag in flags)
            and all(_workspace_path(cwd, path) for path in positional)
        )
    if executable == "rg":
        if flags == ["--files"]:
            return all(_workspace_path(cwd, path) for path in positional)
        return len(positional) >= 2 and all(
            flag in {
                "-n", "--line-number", "-i", "--ignore-case", "-F", "--fixed-strings",
                "-l", "--files-with-matches", "-c", "--count", "-S", "--smart-case",
            }
            for flag in flags
        ) and all(_workspace_path(cwd, path) for path in positional[1:])
    return False
