from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from keyline_agent.context import ContextBudgetPolicy, ContextPressureError
from keyline_agent.context.budget import compact_json, estimate_model_context
from keyline_agent.context.manager import AgentContextManager
from keyline_agent.models.base import ModelLimits
from keyline_agent.models.errors import ModelProviderError
from keyline_agent.models.protocol import ModelMessage, ModelTurn
from keyline_agent.models.scripted import ScriptedModel
from keyline_agent.runtime.state import (
    Dependency,
    DependencyKind,
    PlanStatus,
    PlanStep,
    Run,
    Session,
)
from keyline_agent.storage.errors import StorageError
from tests.history_support import compaction_turn, ingest, run_async


class Characters:
    def estimate_text(self, text: str) -> int:
        return len(text)


def setup_context(
    path: Path, *, recent: int = 250, window: int = 12_000, trigger: float = 0.25,
) -> tuple[Session, Run, AgentContextManager]:
    session = Session(workspace=path)
    run = Run(session_id=session.session_id, agent_spec_id="test")
    policy = ContextBudgetPolicy(
        context_window_tokens=window,
        reserved_output_tokens=0,
        pressure_trigger_ratio=trigger,
        protected_recent_tokens=recent,
    )
    return session, run, AgentContextManager(policy, Characters())


def message(text: str, run_id: str = "") -> ModelMessage:
    return ModelMessage("user", ({"type": "text", "text": text},), run_id=run_id)


def payload(model: ScriptedModel, index: int = 0):
    request = model.contexts[index]
    assert model.tool_sets[index] == ()
    assert len(request.messages) == 1 and request.messages[0].role == "user"
    return json.loads(request.messages[0].content[0]["text"])


@run_async
async def test_compaction_rolls_memory_and_replaces_the_anchored_handoff(tmp_path: Path) -> None:
    session, run, manager = setup_context(tmp_path, recent=100)
    run.plan.append(PlanStep("Verify the parser", PlanStatus.IN_PROGRESS))
    dependency = Dependency(tool_call_id="ask", kind=DependencyKind.TEXT, prompt="Which version?")
    run.add_dependency(dependency)
    recent = message("Use Python 3.11 or later", run.run_id)
    history = (message("Earlier unrelated conversation " + "x" * 3100), recent)
    ingest(manager, session, history)
    before = manager.build(session, run, instructions="Recover malformed input.")
    assert manager.measure_pressure(session, run, ()) >= manager.policy.pressure_trigger_tokens
    assert manager.build(session, run, instructions="Recover malformed input.") == before

    model = ScriptedModel([
        compaction_turn("Earlier topic discussed", state="First snapshot"),
        compaction_turn("Earlier topic, then changed parser", state="Second snapshot"),
    ])
    first = await manager.prepare(
        session, run, (), model=model, instructions="Recover malformed input.",
    )
    request = payload(model)
    assert request["old_working_memory"] is request["old_handoff"] is None
    assert request["messages_to_compress"] == [history[0].as_dict()]
    assert request["retained_messages"] == [recent.as_dict()]
    assert request["runtime_state"]["agent_instructions"] == "Recover malformed input."
    assert request["runtime_state"]["plan"] == [
        {"text": "Verify the parser", "status": "in_progress"},
    ]
    assert "dependencies" not in request["runtime_state"]
    assert "Verify the parser" not in first.system_prompt
    assert first.messages[0].content[0]["text"] == "Working Memory\nEarlier topic discussed"
    assert first.messages[1] == recent
    assert first.messages[2].role == "assistant" and "First snapshot" in str(first.messages[2])
    assert first.messages[-1].role == "user"
    assert run.run_id not in first.messages[-1].content[0]["text"]
    assert json.loads(first.messages[-1].content[0]["text"].splitlines()[-1]) == {"steps": [
        {"text": "Verify the parser", "status": "in_progress"},
    ]}
    assert manager.message_count(session.context_scope) == 2
    assert len(model.contexts) == 1

    run.plan = [PlanStep("Verify the parser", PlanStatus.COMPLETED)]
    new_messages = (message("Changed parser " + "y" * 3200), message("Please verify"))
    ingest(manager, session, new_messages, start=2)
    assert manager.build(session, run).messages == (*first.messages, *new_messages)
    second = await manager.prepare(session, run, (), model=model, instructions="")
    request = payload(model, 1)
    assert request["old_working_memory"] == "Earlier topic discussed"
    assert request["old_handoff"]["current_state"] == "First snapshot"
    assert request["transcript_offsets"]["old_handoff_after_message"] == 1
    assert request["messages_to_compress"] == [recent.as_dict(), new_messages[0].as_dict()]
    assert request["retained_messages"] == [new_messages[1].as_dict()]
    assert second.messages[0].content[0]["text"] == (
        "Working Memory\nEarlier topic, then changed parser"
    )
    assert second.messages[1] == new_messages[1]
    assert "Second snapshot" in str(second.messages[-2])
    assert "First snapshot" not in str(second.messages)
    assert json.loads(second.messages[-1].content[0]["text"].splitlines()[-1]) == {"steps": [
        {"text": "Verify the parser", "status": "completed"},
    ]}
    assert manager.message_count(session.context_scope) == 4


@run_async
async def test_retruncating_boundary_only_compacts_newly_removed_text(tmp_path: Path) -> None:
    session, run, manager = setup_context(tmp_path, recent=1700, trigger=0.12)
    original = "HEAD " + "首" * 1000 + " DISCARDED_MIDDLE " + "尾" * 1000 + " TAIL"
    model = ScriptedModel([compaction_turn("Memory one"), compaction_turn("Memory two")])
    ingest(manager, session, (message("Older conversation " * 120), message(original, run.run_id)))
    first = await manager.prepare(session, run, (), model=model, instructions="")
    clipped = first.messages[1]
    clipped_text = clipped.content[0]["text"]
    assert clipped.run_id == run.run_id
    assert clipped_text.startswith("HEAD ") and clipped_text.endswith(" TAIL")
    assert "[... middle compacted ...]" in clipped_text
    assert "DISCARDED_MIDDLE" in str(payload(model)["messages_to_compress"])
    assert "DISCARDED_MIDDLE" not in clipped_text
    assert len(compact_json(clipped.as_dict()) + ",") <= 1700

    newer = message("NEW " + "x" * 700)
    ingest(manager, session, (newer,), start=2)
    second = await manager.prepare(session, run, (), model=model, instructions="")
    request = payload(model, 1)
    assert request["transcript_offsets"]["retained_messages_start"] == 1
    assert request["transcript_offsets"]["messages_to_compress_start"] == 1
    replaced = request["messages_to_compress"][0]["content"]
    assert [block["text"][0] for block in replaced] == ["首", "尾"]
    new_clipped = second.messages[1].content[0]["text"]
    assert new_clipped.startswith("HEAD ") and new_clipped.endswith(" TAIL")
    assert new_clipped.count("[... middle compacted ...]") == 1
    assert len(new_clipped) + sum(len(block["text"]) for block in replaced) == len(clipped_text)
    assert "[... middle compacted ...]" not in str(replaced)
    assert "DISCARDED_MIDDLE" not in str(replaced)
    assert second.messages[2] == newer
    assert sum(len(compact_json(item.as_dict()) + ",") for item in second.messages[1:3]) <= 1700


@pytest.mark.parametrize("type_of_second_block", ["text", "thinking"])
@run_async
async def test_truncation_distinguishes_text_from_structured_content(
    tmp_path: Path, type_of_second_block: str,
) -> None:
    session, run, manager = setup_context(tmp_path)
    head = {"type": "text", "text": "HEAD " + "x" * 1600}
    tail = "y" * 1800 + " TAIL"
    second = {"type": "text", "text": tail} if type_of_second_block == "text" else {
        "type": "thinking", "thinking": tail,
    }
    boundary = ModelMessage("assistant", (head, second), run.run_id)
    ingest(manager, session, (boundary,))
    model = ScriptedModel([compaction_turn()])
    context = await manager.prepare(session, run, (), model=model, instructions="")
    request = payload(model)
    if type_of_second_block == "text":
        visible = context.messages[1].content[0]["text"]
        assert visible.startswith("HEAD ") and visible.endswith(" TAIL")
        assert "[... middle compacted ...]" in visible
    else:
        assert request["retained_messages"] == []
        assert request["messages_to_compress"] == [boundary.as_dict()]


def tool_round(run: Run, output: str) -> tuple[ModelMessage, ModelMessage]:
    return (
        ModelMessage("assistant", tuple(
            {"type": "tool_use", "id": call_id, "name": "read_file", "input": {}}
            for call_id in ("a", "b")
        ), run.run_id),
        ModelMessage("user", (
            {"type": "tool_result", "tool_use_id": "a", "content": output},
            {"type": "tool_result", "tool_use_id": "b", "content": "result"},
        ), run.run_id),
    )


@pytest.mark.parametrize("keeps_round", [True, False])
@run_async
async def test_retention_keeps_or_compacts_the_entire_tool_round(
    tmp_path: Path, keeps_round: bool,
) -> None:
    session, run, manager = setup_context(tmp_path)
    pair = tool_round(run, "output " * 50)
    newest = message("next question")
    protected = (*pair, newest) if keeps_round else (newest,)
    manager.policy = replace(
        manager.policy,
        protected_recent_tokens=sum(len(compact_json(item.as_dict()) + ",") for item in protected),
    )
    ingest(manager, session, (message("old " * 850), *pair, newest))
    model = ScriptedModel([compaction_turn()])
    context = await manager.prepare(session, run, (), model=model, instructions="")
    assert context.messages[1:-2] == protected
    request = payload(model)
    where = request["retained_messages"] if keeps_round else request["messages_to_compress"]
    assert [item.as_dict() for item in pair] == (where[:2] if keeps_round else where[-2:])


@run_async
async def test_newest_tool_round_over_recent_budget_leaves_no_partial_result(
    tmp_path: Path,
) -> None:
    session, run, manager = setup_context(tmp_path, recent=300)
    pair = tool_round(run, "output " * 500)
    ingest(manager, session, (message("Investigate"), *pair))
    model = ScriptedModel([compaction_turn()])
    context = await manager.prepare(session, run, (), model=model, instructions="")
    assert len(context.messages) == 3  # Working Memory, Handoff and continuation.
    assert payload(model)["retained_messages"] == []
    assert payload(model)["messages_to_compress"][-2:] == [item.as_dict() for item in pair]


@pytest.mark.parametrize("wrong_result", [False, True])
@run_async
async def test_invalid_tool_round_leaves_history_untouched(
    tmp_path: Path, wrong_result: bool,
) -> None:
    session, run, manager = setup_context(tmp_path)
    calls, results = tool_round(run, "output " * 500)
    messages = [message("old " * 850), calls]
    if wrong_result:
        messages.append(replace(results, content=results.content[:1]))
    ingest(manager, session, messages)
    model = ScriptedModel([])
    before = manager.build(session, run)
    with pytest.raises(ContextPressureError, match="intact tool calls and results"):
        await manager.prepare(session, run, (), model=model, instructions="")
    assert model.contexts == []
    assert manager.build(session, run) == before
    assert manager.pending_checkpoint(session.context_scope) is None


@pytest.mark.parametrize(
    "turns,error,match",
    [
        ([], ModelProviderError, "ran out of turns"),
        ([ModelTurn(({"type": "text", "text": "{"},), stop_reason="end_turn")],
         ContextPressureError, "invalid Working Memory or Handoff"),
        ([ModelTurn(({"type": "text", "text": '{"working_memory":"x","handoff":{}}'},),
                    stop_reason="end_turn")],
         ContextPressureError, "invalid Working Memory or Handoff"),
        ([compaction_turn("x" * 2500)], ContextPressureError, "exceeds its retained token limit"),
        ([compaction_turn("x" * 3800)], ContextPressureError, "did not reduce"),
        ([compaction_turn("x" * 12_000)], ContextPressureError, "exceeds the hard"),
    ],
)
@run_async
async def test_failed_compaction_does_not_commit(
    tmp_path: Path, turns: list[ModelTurn], error: type[Exception], match: str,
) -> None:
    session, run, manager = setup_context(tmp_path)
    manager.policy = replace(manager.policy, compaction_summary_tokens=2048)
    ingest(manager, session, (message("old " * 850), message("new")))
    model = ScriptedModel(turns)
    before = manager.build(session, run)
    with pytest.raises(error, match=match):
        await manager.prepare(session, run, (), model=model, instructions="")
    assert len(model.contexts) == 1
    assert manager.build(session, run) == before
    assert manager.message_count(session.context_scope) == 2
    assert manager.pending_checkpoint(session.context_scope) is None


@pytest.mark.parametrize(
    ("limits", "expected_output"),
    [
        (ModelLimits(1_048_576, 393_216), 32_768),
        (ModelLimits(1_048_576, 16_000), 16_000),
        (ModelLimits(95_000, 393_216), None),
    ],
)
@run_async
async def test_compaction_budget_uses_provider_capacity(
    tmp_path: Path, limits: ModelLimits, expected_output: int | None,
) -> None:
    session, run, manager = setup_context(tmp_path, window=65_536)
    manager.policy = replace(manager.policy, reserved_output_tokens=8192)
    ingest(manager, session, (message("history " * 8750), message("new")))
    before = manager.build(session, run)

    class LimitedModel(ScriptedModel):
        limits: ModelLimits

    model = LimitedModel([compaction_turn()])
    model.limits = limits
    if expected_output is None:
        with pytest.raises(ContextPressureError, match="provider context limit"):
            await manager.prepare(session, run, (), model=model, instructions="")
        assert model.contexts == [] and manager.build(session, run) == before
    else:
        result = await manager.prepare(session, run, (), model=model, instructions="")
        (request,) = model.contexts
        assert estimate_model_context(request, (), manager.estimator) > 65_536
        assert request.max_tokens == expected_output
        assert estimate_model_context(result, (), manager.estimator) <= 57_344


@run_async
async def test_checkpoint_save_failure_keeps_precompaction_state(tmp_path: Path) -> None:
    session, run, manager = setup_context(tmp_path)
    ingest(manager, session, (message("old " * 850), message("new")))
    before = manager.build(session, run)
    model = ScriptedModel([compaction_turn()])

    def fail_save(checkpoint):
        assert checkpoint.compaction.handoff_at == 2
        raise StorageError("Interrupted checkpoint")

    with pytest.raises(StorageError, match="Interrupted checkpoint"):
        await manager.prepare(
            session, run, (), model=model, instructions="", save_checkpoint=fail_save,
        )
    assert manager.build(session, run) == before
    assert manager.pending_checkpoint(session.context_scope) is None
    assert manager.measure_pressure(session, run, ()) == (
        estimate_model_context(before, (), manager.estimator)
    )
