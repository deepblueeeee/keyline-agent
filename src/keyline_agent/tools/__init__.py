"""Composition root for workspace tools exposed to models."""

from pathlib import Path

from keyline_agent.models.base import ToolDefinition
from keyline_agent.tools.ask_user import ASK_USER_TOOL, prepare_text_dependency
from keyline_agent.tools.delegate import DELEGATE_TOOL
from keyline_agent.tools.files import file_tool_bindings
from keyline_agent.tools.memory import memory_tool_bindings
from keyline_agent.tools.plan import PLAN_TOOL, handle_plan
from keyline_agent.tools.registry import ToolRegistry
from keyline_agent.tools.request_secret import REQUEST_SECRET_TOOL, prepare_secret_dependency
from keyline_agent.tools.secret_command import SECRET_COMMAND_TOOL
from keyline_agent.tools.shell import ApprovalCallback, AsyncApprovalCallback, process_tool_bindings
from keyline_agent.tools.worktree import WORKTREE_TOOLS


def create_default_registry(
    approval: ApprovalCallback, *, async_approval: AsyncApprovalCallback | None = None,
    memory_workspace: Path | None = None,
) -> ToolRegistry:
    """Create the explicit MVP tool registry."""
    registry = ToolRegistry()
    bindings = (*file_tool_bindings(), *process_tool_bindings(approval, async_approval))
    for binding in bindings:
        registry.register(binding)
    if memory_workspace is not None:
        for binding in memory_tool_bindings(memory_workspace):
            registry.register(binding)
    return registry


def runtime_tool_definitions() -> tuple[ToolDefinition, ...]:
    """Return tools whose lifecycle is coordinated directly by the runtime."""
    return (PLAN_TOOL, ASK_USER_TOOL, REQUEST_SECRET_TOOL, SECRET_COMMAND_TOOL, DELEGATE_TOOL,
            *WORKTREE_TOOLS)


__all__ = [
    "ApprovalCallback",
    "DELEGATE_TOOL",
    "PLAN_TOOL",
    "REQUEST_SECRET_TOOL",
    "SECRET_COMMAND_TOOL",
    "ASK_USER_TOOL",
    "ToolRegistry",
    "create_default_registry",
    "handle_plan",
    "prepare_secret_dependency",
    "prepare_text_dependency",
    "runtime_tool_definitions",
]
