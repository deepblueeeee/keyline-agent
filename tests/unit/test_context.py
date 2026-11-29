import json
from copy import deepcopy
from pathlib import Path

import pytest

from keyline_agent.context import (
    ContextStateError,
    SequencedMessage,
)
from keyline_agent.context.manager import AgentContextManager
from keyline_agent.models.protocol import ModelMessage
from keyline_agent.models.scripted import ScriptedModel
from keyline_agent.runtime.state import Dependency, DependencyKind, Run, Session
from keyline_agent.tools import TEXT_WAIT_TOOL
from tests.history_support import ingest, run_async


def _session_run(tmp_path: Path) -> tuple[Session, Run]:
    session = Session(workspace=tmp_path)
    run = Run(goal="Make a focused change", session_id=session.session_id, agent_spec_id="test")
    return session, run


def test_build_preserves_state_and_includes_complete_context(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    messages = [
            ModelMessage(
                role="user",
                content=({"type": "text", "text": "first request"},),
                run_id="earlier-run",
            ),
            ModelMessage(
                role="assistant",
                content=({"type": "text", "text": "first result"},),
                run_id="earlier-run",
            ),
        ]
    original_messages = list(messages)
    original_plan = list(run.plan)
    manager = AgentContextManager(scope_id=run.context_scope_id)
    ingest(manager, session, messages)

    context = manager.build(session, run)

    assert context.goal == run.goal
    assert context.workspace == str(tmp_path)
    assert context.plan == ()
    assert context.messages == tuple(original_messages)
    assert context.system_prompt.startswith("Harness protocol\n")
    assert "\n\nAgent instructions\n(none)\n\nRuntime state\n" in context.system_prompt
    state = json.loads(context.system_prompt.split("\n\nRuntime state\n", 1)[1])
    assert state["goal"] == run.goal
    assert state["workspace"] == str(tmp_path)
    assert state["plan"] == []
    assert "wait_for_text" not in context.system_prompt
    assert "read_file" not in context.system_prompt
    assert messages == original_messages
    assert run.plan == original_plan


def test_build_renders_current_plan(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    run.plan.extend(["Inspect the implementation", "Run focused tests"])

    context = AgentContextManager().build(session, run)

    assert context.plan == ("Inspect the implementation", "Run focused tests")
    state = json.loads(context.system_prompt.split("\n\nRuntime state\n", 1)[1])
    assert state["plan"] == ["Inspect the implementation", "Run focused tests"]


@run_async
async def test_tool_protocol_notes_follow_visible_tools_and_agent_instructions(
    tmp_path: Path,
) -> None:
    session, run = _session_run(tmp_path)
    manager = AgentContextManager()
    model = ScriptedModel([])
    context = await manager.prepare(
        session,
        run,
        (TEXT_WAIT_TOOL,),
        model=model,
        instructions="Review the patch for regressions.",
    )

    assert "Agent instructions\nReview the patch for regressions." in context.system_prompt
    assert "wait_for_text" in context.system_prompt
    assert "wait_for_secret" not in context.system_prompt
    assert "read_file" not in context.system_prompt
    assert "update_plan" not in context.system_prompt

    other_session, other_run = _session_run(tmp_path / "other")
    with pytest.raises(ContextStateError, match="belongs to scope"):
        await manager.prepare(
            other_session,
            other_run,
            (),
            model=model,
            instructions="Explore the repository structure.",
        )
    other_manager = AgentContextManager(scope_id=other_run.context_scope_id)
    other = await other_manager.prepare(
        other_session,
        other_run,
        (),
        model=model,
        instructions="Explore the repository structure.",
    )
    assert "Explore the repository structure." in other.system_prompt
    assert "Review the patch" not in other.system_prompt
    assert "wait_for_text" not in other.system_prompt
    assert model.contexts == []
    assert manager.build(
        session, run, (TEXT_WAIT_TOOL,),
        instructions="Review the patch for regressions.",
    ) == context


def test_build_is_read_only_and_requires_explicit_ingress(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    manager = AgentContextManager()

    first = manager.build(session, run)

    messages = [
        ModelMessage("user", ({"type": "text", "text": "new input"},), run.run_id)
    ]
    assert manager.build(session, run) == first

    ingest(manager, session, messages)
    original_messages = deepcopy(messages)
    second = manager.build(session, run)
    third = manager.build(session, run)

    assert first.messages == ()
    assert second == third
    assert messages == original_messages


def test_build_snapshots_runtime_state_and_leaves_message_source_intact(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    dependency = Dependency(
        tool_call_id="ask",
        kind=DependencyKind.TEXT,
        prompt="Which version must remain supported?",
    )
    run.add_dependency(dependency)
    run.plan.append("Check compatibility")
    messages = [
        ModelMessage("user", ({"type": "text", "text": "request"},), "prior"),
        ModelMessage("assistant", ({"type": "text", "text": "response"},), "prior"),
    ]
    manager = AgentContextManager()
    ingest(manager, session, messages)
    context = manager.build(session, run)
    run.plan.clear()
    dependency.prompt = "changed after build"

    state = json.loads(context.system_prompt.split("\n\nRuntime state\n", 1)[1])
    assert state["plan"] == ["Check compatibility"]
    assert state["dependencies"] == [{
        "dependency_id": dependency.dependency_id,
        "tool_call_id": "ask",
        "kind": "text",
        "status": "open",
        "prompt": "Which version must remain supported?",
    }]
    assert context.messages == tuple(messages)
    context.messages[0].content[0]["text"] = "provider mutation"
    messages[0].content[0]["text"] = "transcript mutation"
    updated = manager.build(session, run)
    assert updated.messages[0].content[0]["text"] == "request"
    assert updated.plan == ()
    assert "changed after build" in updated.system_prompt


@pytest.mark.parametrize("sequences", [(1,), (0, 0), (0, 2), (0, 1, 0)])
def test_ingress_rejects_invalid_sequences_without_appending(
    tmp_path: Path, sequences: tuple[int, ...],
) -> None:
    session, run = _session_run(tmp_path)
    manager = AgentContextManager()
    message = ModelMessage("user", ({"type": "text", "text": "input"},), run.run_id)
    with pytest.raises(ContextStateError, match="contiguously"):
        manager.ingest_messages(
            session.context_scope, (SequencedMessage(n, message) for n in sequences),
        )
    assert manager.build(session, run).messages == ()
