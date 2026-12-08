"""Ask the user a non-sensitive question."""

from __future__ import annotations

from keyline_agent.models.base import ToolDefinition
from keyline_agent.models.protocol import ToolCall
from keyline_agent.runtime.state import Dependency, ToolResult

ASK_USER_TOOL = ToolDefinition(
    name="ask_user",
    description=(
        "Ask the user a question when a missing fact or decision is needed to proceed. "
        "Use what you can learn from the request and workspace first. The answer arrives "
        "as a user message. Never ask for passwords, API keys, tokens, or other secrets here."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "minLength": 1,
                "description": "The concise, non-sensitive question to show the user.",
            }
        },
        "required": ["prompt"],
        "additionalProperties": False,
    },
)


def prepare_text_dependency(call: ToolCall) -> Dependency | ToolResult:
    """Validate one request and describe the dependency blocking the run."""
    prompt = call.arguments.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return ToolResult(ok=False, stderr="prompt must be a non-empty string")
    normalized_prompt = prompt.strip()
    return Dependency(
        tool_call_id=call.id,
        prompt=normalized_prompt,
    )
