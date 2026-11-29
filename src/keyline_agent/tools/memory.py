"""Model-facing maintenance tools for live Workspace memory."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from keyline_agent.memory.workspace import (
    WorkspaceMemoryError,
    append_memory,
    edit_memory,
    memory_available,
    memory_revision,
    read_memory,
)
from keyline_agent.models.base import ToolDefinition
from keyline_agent.runtime.state import ReplayPolicy, ToolResult
from keyline_agent.tools.registry import ToolBinding, ToolHandler


def _definition(
    name: str, description: str, properties: dict[str, Any], required: list[str],
) -> ToolDefinition:
    return ToolDefinition(name, description, {
        "type": "object", "properties": properties, "required": required,
        "additionalProperties": False,
    })


READ_MEMORY_TOOL = _definition(
    "read_memory", "Read the complete live Workspace memory and its revision.", {}, [],
)
APPEND_MEMORY_TOOL = _definition(
    "append_memory", "Append a durable Markdown entry to the latest Workspace memory.",
    {"content": {"type": "string", "minLength": 1}}, ["content"],
)
EDIT_MEMORY_TOOL = _definition(
    "edit_memory",
    "Replace one exact match in live Workspace memory. Use empty new_text to delete.",
    {
        "old_text": {"type": "string", "minLength": 1},
        "new_text": {"type": "string"},
        "expected_revision": {
            "type": "string", "pattern": "^[0-9a-f]{64}$",
            "description": "Use the revision from read_memory for an entire file reorganization.",
        },
    },
    ["old_text", "new_text"],
)
MEMORY_WRITE_TOOLS = frozenset({APPEND_MEMORY_TOOL.name, EDIT_MEMORY_TOOL.name})


def _read(workspace: Path, arguments: Mapping[str, Any]) -> ToolResult:
    if arguments:
        return ToolResult(False, stderr="Invalid workspace memory tool arguments")
    content = read_memory(workspace)
    return ToolResult(True, stdout=f"Revision: {memory_revision(content)}\n\n{content}")


def _append(workspace: Path, arguments: Mapping[str, Any]) -> ToolResult:
    content = arguments.get("content")
    if arguments.keys() != {"content"} or not isinstance(content, str):
        return ToolResult(False, stderr="Invalid workspace memory tool arguments")
    revision = append_memory(workspace, content)
    return ToolResult(True, stdout=f"Workspace memory appended. Revision: {revision}")


def _edit(workspace: Path, arguments: Mapping[str, Any]) -> ToolResult:
    old = arguments.get("old_text")
    new = arguments.get("new_text")
    expected = arguments.get("expected_revision")
    if (
        arguments.keys() - {"old_text", "new_text", "expected_revision"}
        or not isinstance(old, str) or not isinstance(new, str)
        or ("expected_revision" in arguments and not isinstance(expected, str))
    ):
        return ToolResult(False, stderr="Invalid workspace memory tool arguments")
    revision = edit_memory(workspace, old, new, expected_revision=expected)
    return ToolResult(True, stdout=f"Workspace memory edited. Revision: {revision}")


def memory_tool_bindings(workspace: Path) -> tuple[ToolBinding, ...]:
    """Bind live memory tools to the session workspace, including for child worktrees."""
    if not memory_available(workspace):
        return ()

    def bind(handler: ToolHandler) -> ToolHandler:
        def execute(_checkout: Path, arguments: Mapping[str, Any]) -> ToolResult:
            try:
                return handler(workspace, arguments)
            except WorkspaceMemoryError as exc:
                return ToolResult(False, stderr=str(exc))

        return execute

    read = bind(_read)
    return (
        ToolBinding(READ_MEMORY_TOOL, read, ReplayPolicy.AUTO, prepare=read),
        ToolBinding(APPEND_MEMORY_TOOL, bind(_append), ReplayPolicy.MANUAL),
        ToolBinding(EDIT_MEMORY_TOOL, bind(_edit), ReplayPolicy.MANUAL),
    )
