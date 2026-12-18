from __future__ import annotations

import os
from pathlib import Path

import pytest

from keyline_agent.config.approval import ApprovalMode, requires_approval


@pytest.mark.parametrize(
    "argv",
    [
        ("pwd",),
        ("ls", "-la", "."),
        ("ls", "-la", "-R"),
        ("ls", "-laR", "--", "-local"),
        ("rg", "--files", "src"),
        ("rg", "-n", "needle", "src"),
        ("rg", "-n", "--ignore-case", "--", "-needle", "src", "tests"),
        ("cat", "-n", "pyproject.toml"),
        ("wc", "-l", "README.md", "pyproject.toml"),
        ("ruff", "check", "--no-fix", "--no-cache", "src"),
    ],
)
def test_dangerous_only_skips_prompt_for_recognized_commands(
    tmp_path: Path, argv: tuple[str, ...]
) -> None:
    assert not requires_approval(ApprovalMode.DANGEROUS_ONLY, tmp_path, argv)
    assert requires_approval(ApprovalMode.ALWAYS_ASK, tmp_path, argv)


@pytest.mark.parametrize(
    "argv",
    [
        ("rm", "-rf", "."),
        ("git", "reset", "--hard"),
        ("git", "status", "--short"),
        ("git", "diff", "--no-ext-diff"),
        ("git", "diff", "--output=changed.txt"),
        ("sh", "-c", "rm -rf ."),
        ("python", "-c", "print('execute')"),
        ("pytest", "--basetemp", "../outside"),
        ("ruff", "check", "--fix", "src"),
        ("ruff", "check", "src"),
        ("pytest", "tests/unit", "-q"),
        ("python", "-m", "pytest", "tests/unit", "-q"),
        ("mypy", "src"),
        ("rg", "needle", "--pre=script"),
        ("rg", "needle", "../outside"),
        ("rg", "needle"),
        ("rg", "--follow", "needle", "."),
        ("rg", "--files", "/etc"),
        ("ls", "-lRL"),
        ("ls", "-laR", "--", "../outside"),
        ("cat", "-"),
        ("unknown-tool",),
        ("./pytest", "-q"),
    ],
)
def test_dangerous_only_prompts_for_dangerous_or_unknown_commands(
    tmp_path: Path, argv: tuple[str, ...]
) -> None:
    assert requires_approval(ApprovalMode.DANGEROUS_ONLY, tmp_path, argv)
    assert not requires_approval(ApprovalMode.ALLOW_ALL, tmp_path, argv)


def test_workspace_path_symlink_does_not_bypass_classification(tmp_path: Path) -> None:
    (tmp_path / "outside").symlink_to(tmp_path.parent, target_is_directory=True)

    assert requires_approval(ApprovalMode.DANGEROUS_ONLY, tmp_path, ("rg", "needle", "outside"))
    assert requires_approval(ApprovalMode.DANGEROUS_ONLY, tmp_path, ("ls", "-R", "outside"))


def test_workspace_executable_needs_approval_even_with_a_recognized_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary = tmp_path / "bin" / "ls"
    binary.parent.mkdir()
    binary.write_text("fake executable", encoding="utf-8")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", f"bin{os.pathsep}{os.defpath}")

    assert requires_approval(ApprovalMode.DANGEROUS_ONLY, tmp_path, ("ls", "-laR"))


def test_secret_command_is_sensitive_in_middle_mode(tmp_path: Path) -> None:
    argv = ("rg", "needle", "src")

    assert requires_approval(
        ApprovalMode.DANGEROUS_ONLY, tmp_path, argv, with_secret=True
    )
    assert not requires_approval(
        ApprovalMode.ALLOW_ALL, tmp_path, argv, with_secret=True
    )


def test_middle_mode_does_not_autoapprove_home_directory_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    assert requires_approval(ApprovalMode.DANGEROUS_ONLY, tmp_path, ("ls", "-laR"))


def test_custom_state_directory_blocks_recursive_auto_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = tmp_path / "private" / "keyline"
    monkeypatch.setenv("KEYLINE_HOME", str(state))

    assert requires_approval(ApprovalMode.DANGEROUS_ONLY, tmp_path, ("ls", "-laR"))
    assert requires_approval(ApprovalMode.DANGEROUS_ONLY, state, ("ls", "-laR"))
