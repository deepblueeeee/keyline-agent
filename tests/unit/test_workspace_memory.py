from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from keyline_agent.config.paths import workspace_memory_root
from keyline_agent.memory.workspace import (
    MEMORY_TOKEN_LIMIT,
    WorkspaceMemoryError,
    append_memory,
    edit_memory,
    memory_revision,
    read_memory,
)
from keyline_agent.tools import create_default_registry


def test_memory_uses_canonical_workspace_and_keeps_projects_separate(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(first, target_is_directory=True)

    assert read_memory(first) == ""
    assert not workspace_memory_root().exists()
    revision = append_memory(first, "Run focused tests before the full suite.")
    assert revision == memory_revision(read_memory(alias))
    assert read_memory(second) == ""
    assert read_memory(first) == "Run focused tests before the full suite.\n"
    assert len(list(workspace_memory_root().iterdir())) == 1
    assert not list(first.iterdir()) and not list(second.iterdir())


def test_local_edits_preserve_intervening_appends_and_revision_guards(tmp_path: Path) -> None:
    old_revision = append_memory(tmp_path, "Prefer simple dataclasses.")
    old = read_memory(tmp_path)
    append_memory(tmp_path, "Retain the original protocol.")

    with pytest.raises(WorkspaceMemoryError, match="revision changed"):
        edit_memory(tmp_path, old, "New layout", expected_revision=old_revision)
    edit_memory(tmp_path, "Prefer simple dataclasses.", "Use frozen dataclasses.")
    with pytest.raises(WorkspaceMemoryError, match="exactly once"):
        edit_memory(tmp_path, "Prefer simple dataclasses.", "Overwrite")
    edit_memory(tmp_path, "\nRetain the original protocol.\n", "")
    assert read_memory(tmp_path) == "Use frozen dataclasses.\n"

    append_memory(tmp_path, "aaaa")
    with pytest.raises(WorkspaceMemoryError, match="exactly once"):
        edit_memory(tmp_path, "aaa", "x")
    assert read_memory(tmp_path).endswith("aaaa\n")


def test_concurrent_processes_append_to_latest_memory(tmp_path: Path) -> None:
    entries = [f"Verified practice {index}" for index in range(12)]
    with ProcessPoolExecutor(max_workers=3) as workers:
        pending = [workers.submit(append_memory, tmp_path, entry) for entry in entries]
        assert len({item.result(timeout=15) for item in pending}) == len(entries)
    assert sorted(read_memory(tmp_path).strip().split("\n\n")) == sorted(entries)


def test_refuses_oversize_write_and_allows_shrinking_existing_memory(tmp_path: Path) -> None:
    old = "x" * (3 * MEMORY_TOKEN_LIMIT + 1)
    append_memory(tmp_path, "Original")
    (path,) = workspace_memory_root().glob("*/memory.md")
    path.write_text(old, encoding="utf-8")
    with pytest.raises(WorkspaceMemoryError, match="limit 4096"):
        append_memory(tmp_path, "One more entry")
    assert read_memory(tmp_path) == old
    edit_memory(tmp_path, old, "A shorter note", expected_revision=memory_revision(old))
    assert read_memory(tmp_path) == "A shorter note"


def test_failed_atomic_replace_leaves_live_memory_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    append_memory(tmp_path, "Original")
    (path,) = workspace_memory_root().glob("*/memory.md")

    def fail_replace(*_args: object) -> None:
        raise OSError("Injected commit failure")

    monkeypatch.setattr("keyline_agent.memory.workspace.os.replace", fail_replace)
    with pytest.raises(WorkspaceMemoryError, match="Could not access or save"):
        append_memory(tmp_path, "Rejected")
    assert path.read_text(encoding="utf-8") == "Original\n"
    assert {item.name for item in path.parent.iterdir()} == {"memory.md", ".lock"}


@pytest.mark.parametrize("credential", [
    "secret_" + "a" * 31 + "-",
    "sk-" + "b" * 30,
    "SERVICE_PASSWORD = token123",
    "-----BEGIN OPENSSH PRIVATE KEY-----",
])
def test_rejects_recognizable_credentials(tmp_path: Path, credential: str) -> None:
    append_memory(tmp_path, "Set SERVICE_PASSWORD via the secure input tool.")
    with pytest.raises(WorkspaceMemoryError, match="cannot contain credentials"):
        append_memory(tmp_path, credential)
    assert read_memory(tmp_path) == "Set SERVICE_PASSWORD via the secure input tool.\n"


def test_file_tools_cannot_read_search_or_edit_private_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, project = tmp_path / "state", tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("KEYLINE_HOME", str(home))
    append_memory(project, "private project convention")
    (memory,) = workspace_memory_root().glob("*/memory.md")
    (tmp_path / "alias.md").symlink_to(memory)
    tools = create_default_registry(lambda *_args: True)
    for path in (str(memory.relative_to(tmp_path)), "alias.md"):
        assert not tools.execute("read_file", tmp_path, {"path": path}).ok
        assert not tools.execute("write_file", tmp_path, {"path": path, "content": "bypass"}).ok
        assert not tools.execute("edit_file", tmp_path, {
            "path": path, "old_text": "private project", "new_text": "changed",
        }).ok
    listing = tools.execute("list_files", tmp_path, {})
    assert listing.ok and "memory.md" not in listing.stdout and "alias.md" not in listing.stdout
    results = tools.execute("search_files", tmp_path, {"query": "private project"})
    assert results.ok and "alias.md" not in results.stdout and "memory.md" not in results.stdout
    assert read_memory(project) == "private project convention\n"


def test_rejects_memory_location_inside_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KEYLINE_HOME", str(tmp_path / "state"))
    with pytest.raises(WorkspaceMemoryError, match="outside the workspace"):
        read_memory(tmp_path)
    assert not workspace_memory_root().exists()
