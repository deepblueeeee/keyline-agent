"""Stable agent configuration; execution state belongs to Run."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from keyline_agent.context.budget import ContextBudgetPolicy
from keyline_agent.runtime.errors import AgentLoopError
from keyline_agent.runtime.state import Run


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """An agent's profile, model, tool allowance and default budget."""

    spec_id: str
    model_name: str
    instructions: str
    profile: str = ""
    allowed_tools: frozenset[str] = frozenset()
    default_budget: ContextBudgetPolicy = field(default_factory=ContextBudgetPolicy)
    default_max_steps: int = 0

    def __post_init__(self) -> None:
        if not self.spec_id or not self.model_name or not self.instructions:
            raise ValueError("Agent spec needs an identity, model, and instructions")
        if isinstance(self.allowed_tools, str):
            raise ValueError("Allowed tools must be a collection of names")
        tools = frozenset(self.allowed_tools)
        if any(not isinstance(tool, str) or not tool for tool in tools):
            raise ValueError("Allowed tool names must be non-empty strings")
        if type(self.default_max_steps) is not int or self.default_max_steps < 0:
            raise ValueError("Agent step budget must be a non-negative integer")
        if self.default_budget.hard_input_tokens <= 0:
            raise ValueError("Agent context budget must allow model input")
        object.__setattr__(self, "allowed_tools", tools)


_CODING_INSTRUCTIONS = """You are Keyline, a local coding agent operating on one workspace.

- Investigate enough repository context before choosing an approach or modifying files.
- For non-trivial work, keep a short provisional plan and revise it when evidence changes.
  Simple requests do not need a plan.
- After locating the relevant code, read only the needed ranges, analyze its behavior,
  and test a specific hypothesis. Make targeted changes. Broaden exploration only to
  answer a concrete open question.
- Adjust your approach based on tool feedback and known environment limits. Retry a
  failed action only when its inputs or conditions change, or new evidence warrants it.
- Ask for a missing fact only when it cannot be inferred from the request or repository.
- Prioritize checks for the requested behavior and related behavior the change could
  affect. Use passing tests as evidence for what they cover. Report which checks passed,
  failed, were skipped, or could not run.
- Continue while there is a concrete unresolved issue you can address. Once you have
  run the relevant checks you can and reviewed the final diff for any edits, finish
  promptly with a concise summary of changes, validation, and remaining issues."""

_DELEGATION_INSTRUCTIONS = """
- You may delegate bounded exploration to explorer or independent review to reviewer.
  Delegate independent code changes to up to three implementers per batch. Give each a
  self-contained goal and acceptance criteria. Their changes remain on separate Git branches.
  Use target_run_id to send an explorer or reviewer to a finished implementer's worktree."""

_DEMO_INSTRUCTIONS = "Complete the isolated coding demo and verify the result."
_EXPLORER_INSTRUCTIONS = (
    "Explore the workspace for the assigned goal. Read relevant files, report concrete "
    "findings with paths, and do not edit files."
)
_REVIEWER_INSTRUCTIONS = (
    "Review the assigned code or change independently. Report specific defects and "
    "evidence with paths. Do not edit files."
)


_IMPLEMENTER_INSTRUCTIONS = (
    _CODING_INSTRUCTIONS
    + "\nYour workspace is your own Git worktree. Keep changes within the delegated scope. "
    "Use relative paths, keep the assigned branch checked out, and use a worktree-local "
    "environment when tests need project dependencies. "
    "Leave your changes for the runtime to save. Report the files changed, checks run, "
    "and remaining issues."
)


def main_agent_spec(
    model_name: str,
    allowed_tools: Iterable[str],
    budget: ContextBudgetPolicy,
) -> AgentSpec:
    """Build the configured main coding agent."""
    tools = frozenset(allowed_tools)
    instructions = _CODING_INSTRUCTIONS
    if "delegate" in tools:
        instructions += _DELEGATION_INSTRUCTIONS
    if "inspect_changes" in tools:
        instructions += "\n- Use inspect_changes to inspect an implementer's saved diff and tests."
    if "integrate_changes" in tools:
        instructions += (
            "\n- Use integrate_changes to accept changes in the order you choose. "
            "Handle any merge conflicts."
        )
    return AgentSpec(
        spec_id="main",
        model_name=model_name,
        instructions=instructions,
        allowed_tools=tools,
        default_budget=budget,
    )


def demo_agent_spec(allowed_tools: Iterable[str]) -> AgentSpec:
    """Build the scripted demo agent."""
    return AgentSpec(
        spec_id="demo",
        model_name="scripted",
        instructions=_DEMO_INSTRUCTIONS,
        allowed_tools=frozenset(allowed_tools),
    )


def child_agent_specs(model_name: str, budget: ContextBudgetPolicy) -> tuple[AgentSpec, ...]:
    """Configured, non-persisted child profiles available to the main agent."""
    read_tools = frozenset({"read_file", "search_files", "wait_for_text", "read_memory"})
    return (
        AgentSpec(
            "explorer",
            model_name,
            _EXPLORER_INSTRUCTIONS,
            allowed_tools=read_tools,
            default_budget=budget,
        ),
        AgentSpec(
            "reviewer",
            model_name,
            _REVIEWER_INSTRUCTIONS,
            allowed_tools=read_tools,
            default_budget=budget,
        ),
        AgentSpec(
            "implementer",
            model_name,
            _IMPLEMENTER_INSTRUCTIONS,
            allowed_tools=read_tools | {
                "list_files", "edit_file", "write_file", "run_shell", "run_tests",
                "wait_for_secret", "run_command_with_secret",
            },
            default_budget=budget,
        ),
    )


def model_name_for_run(run: Run, agent_spec: AgentSpec) -> str:
    """Select the model from current config, never the stored run record."""
    if agent_spec.spec_id != run.agent_spec_id:
        raise AgentLoopError(f"Agent spec {run.agent_spec_id} is unavailable")
    return agent_spec.model_name
