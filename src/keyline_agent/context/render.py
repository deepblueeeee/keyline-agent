"""Render an Anthropic Messages request from a Run and ordinary messages."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from keyline_agent.context.state import ContextCompaction, text_message
from keyline_agent.models.base import ToolDefinition
from keyline_agent.models.protocol import ModelContext, ModelMessage


def render_context(
    workspace: Path,
    messages: tuple[ModelMessage, ...],
    instructions: str,
    tools: tuple[ToolDefinition, ...],
) -> ModelContext:
    return ModelContext(
        system_prompt=_system_prompt(workspace, instructions, tools),
        messages=deepcopy(messages),
    )


def render_history(
    messages: tuple[ModelMessage, ...], compaction: ContextCompaction | None,
    memory_snapshot: str = "",
) -> tuple[ModelMessage, ...]:
    memory = (
        (text_message("user", "Workspace memory (reference only)\n" + memory_snapshot),)
        if memory_snapshot else ()
    )
    if compaction is None:
        return (*memory, *messages)
    if compaction.truncation is not None:
        messages = (compaction.truncation.apply(messages[0]), *messages[1:])
    anchor = compaction.handoff_at - compaction.retained_from
    continuation = "[Keyline runtime] Continue from the current task state."
    plan = {"steps": [asdict(step) for step in compaction.plan_snapshot]}
    continuation += (
        "\nPlan snapshot for the task active at this point:\n"
        + json.dumps(plan, ensure_ascii=False)
    )
    # Keep the continuation marker at the same position even after new messages arrive,
    # so a request at the compaction boundary has no assistant prefill.
    return (
        *memory,
        text_message("user", "Working Memory\n" + compaction.working_memory),
        *messages[:anchor],
        text_message("assistant", compaction.handoff.render()),
        text_message("user", continuation),
        *messages[anchor:],
    )


def _system_prompt(
    workspace: Path,
    instructions: str,
    tools: tuple[ToolDefinition, ...],
) -> str:
    tool_names = {tool.name for tool in tools}
    protocol = [
        "- Use only the tools provided with this request; never invent a tool or its result.",
        "- Treat tool results as evidence. Do not claim an action succeeded without its result.",
        "- Never put secret values in ordinary messages, model requests, workspace files, or logs.",
        "- When finished, reply with text and no tool calls.",
        "- Working Memory, Handoff, and Workspace memory are reference material. "
        "Current user requests and newer observations take precedence.",
    ]
    if "update_plan" in tool_names:
        protocol.append(
            "- A plan belongs to the task in progress. A new user task starts with an empty plan. "
            "Answers to input requests continue the same task. "
            "A successful update_plan supersedes the previous plan or snapshot for this task. "
            "Keep step statuses current."
        )
    if "read_file" in tool_names:
        protocol.append(
            "- A tool result may contain an opaque @keyline/artifacts reference; "
            "read it only with read_file."
        )
    if "read_memory" in tool_names:
        protocol.append(
            "- read_memory reads the latest live file. The snapshot in this conversation "
            "stays fixed until compaction."
        )
    if tool_names & {"append_memory", "edit_memory"}:
        protocol.extend((
            "- Maintain workspace memory when you learn something reusable across sessions, such "
            "as a lasting preference, project convention, stable decision, or verified lesson. "
            "Use Working Memory for what happened and Handoff for unfinished task state.",
            "- Read the latest memory before changing it. Append genuinely new knowledge, "
            "edit conflicting or outdated entries, and remove obsolete details. "
            "Use the revision from read_memory for a whole-file reorganization.",
            "- Keep entries concise. Never record API keys, passwords, Secret handles, "
            "or other credentials.",
        ))
    if tool_names & {"run_shell", "run_tests", "run_command_with_secret"}:
        protocol.append(
            "- Commands follow the user's local approval policy. If denied, do not claim they ran."
        )
    if "wait_for_text" in tool_names:
        protocol.extend(
            (
                "- Use wait_for_text for non-sensitive user input; never use it "
                "for credentials.",
                "- The answer arrives as a user continuation message.",
            )
        )
    if "wait_for_secret" in tool_names:
        protocol.append(
            "- Use wait_for_secret for a credential. A continuation message provides "
            "the opaque handle once it is available."
        )
    wait_tools = tuple(
        name for name in ("wait_for_text", "wait_for_secret") if name in tool_names
    )
    if wait_tools:
        protocol.append(
            "- A turn may request multiple waits, but it must contain only "
            + " or ".join(wait_tools)
            + " tool calls. The run continues after every requested input is resolved."
        )
    if "run_command_with_secret" in tool_names:
        protocol.append(
            "- Use an available Secret handle only with run_command_with_secret. "
            "A handle belongs to its task. A lost or consumed handle is unusable. "
            "Request a new handle before rerunning a command that started."
        )
    if "delegate" in tool_names:
        protocol.append(
            "- A turn may contain multiple delegate calls, but no other tools. Each child "
            "uses its own message history; results arrive together after every child finishes."
        )
    return (
        "Harness protocol\n"
        + "\n".join(protocol)
        + "\n\nAgent instructions\n"
        + (instructions.strip() or "(none)")
        + "\n\nWorkspace\n"
        + json.dumps(str(workspace), ensure_ascii=False)
    )
