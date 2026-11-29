"""Definition and handler for the model-facing plan tool."""

from __future__ import annotations

from keyline_agent.models.base import ToolDefinition
from keyline_agent.models.protocol import ToolCall
from keyline_agent.runtime.state import PlanStatus, Run, ToolResult, parse_plan

PLAN_TOOL = ToolDefinition(
    name="update_plan",
    description=(
        "Replace the current run's optional short plan. Use this for non-trivial, multi-step work "
        "after initial investigation. Update when the approach or a step status changes. "
        "Submit empty steps to clear the plan. Do not call this tool for simple work "
        "that does not benefit from progress tracking."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "minLength": 1},
                        "status": {"type": "string", "enum": list(PlanStatus)},
                    },
                    "required": ["text", "status"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["steps"],
        "additionalProperties": False,
    },
)


def handle_plan(run: Run, call: ToolCall) -> ToolResult:
    """Validate and replace the run's current short plan."""
    try:
        if call.arguments.keys() != {"steps"}:
            raise ValueError
        plan = parse_plan(call.arguments["steps"])
    except (TypeError, ValueError):
        return ToolResult(
            ok=False,
            stderr="steps must contain text and a pending, in_progress, or completed status",
        )
    run.plan = plan
    return ToolResult(ok=True, stdout="Plan updated")
