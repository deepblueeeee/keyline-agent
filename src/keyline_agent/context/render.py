"""Render an Anthropic Messages request from a Run and ordinary messages."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from keyline_agent.context.state import ContextCompaction, text_message
from keyline_agent.models.base import ToolDefinition
from keyline_agent.models.protocol import ModelContext, ModelMessage
from keyline_agent.runtime.state import Run


def render_context(
    run: Run,
    workspace: Path,
    messages: tuple[ModelMessage, ...],
    instructions: str,
    tools: tuple[ToolDefinition, ...],
) -> ModelContext:
    return ModelContext(
        system_prompt=_system_prompt(
            {"run_id": run.run_id, **runtime_state(run, workspace)}, instructions, tools,
        ),
        workspace=str(workspace),
        messages=deepcopy(messages),
    )


def runtime_state(run: Run, workspace: Path) -> dict[str, object]:
    return {
        "workspace": str(workspace),
        "dependencies": [
            {
                "dependency_id": dependency.dependency_id,
                "tool_call_id": dependency.tool_call_id,
                "kind": dependency.kind.value,
                "prompt": dependency.prompt,
                "status": dependency.status.value,
            }
            for dependency in run.dependencies
        ],
    }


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
    if compaction.plan_snapshot:
        plan = [asdict(step) for step in compaction.plan_snapshot]
        continuation += (
            f"\nPlan snapshot at compaction for run {compaction.plan_run_id}:\n"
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
    state: dict[str, object],
    instructions: str,
    tools: tuple[ToolDefinition, ...],
) -> str:
    tool_names = {tool.name for tool in tools}
    protocol = [
        "- Use only the tools provided with this request; never invent a tool or its result.",
        "- Treat tool results as evidence. Do not claim an action succeeded without its result.",
        "- Never put secret values in ordinary messages, model requests, workspace files, or logs.",
        "- When finished, reply with text and no tool calls.",
        "- Working Memory and Handoff are historical records. Later messages and current "
        "Runtime state take precedence over obsolete information in them.",
        "- Treat Workspace memory as reference material. Current user requests, Runtime state, "
        "and observed evidence take precedence.",
        "- Plans are scoped to the run identified by Runtime state. Earlier runs' plans "
        "are historical, and a new run starts without a plan.",
    ]
    if "update_plan" in tool_names:
        protocol.append(
            "- A successful update_plan supersedes the previous plan or snapshot for this run. "
            "If using a plan, keep step statuses current as work progresses and completes."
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
                "- Its tool result registers a dependency. The answer arrives later as "
                "a user continuation message.",
            )
        )
    if "wait_for_secret" in tool_names:
        protocol.append(
            "- Use wait_for_secret for a credential. Its result contains an "
            "opaque handle, never the secret value."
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
            "- Pass an available one-time secret handle only to run_command_with_secret. "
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
        + "\n\nRuntime state\n"
        + json.dumps(state, ensure_ascii=False)
    )
