from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from keyline_agent.context import ContextBudgetPolicy
from keyline_agent.context.manager import AgentContextManager
from keyline_agent.models.base import ToolDefinition
from keyline_agent.models.protocol import (
    ModelContext,
    ModelMessage,
    ModelTurn,
    ModelUsage,
    ToolCall,
)
from keyline_agent.models.scripted import ScriptedModel
from keyline_agent.runtime.dependencies import resolve_text_dependency
from keyline_agent.runtime.loop import continue_run, start_run
from keyline_agent.runtime.recovery import resume_paused_run, resume_run
from keyline_agent.runtime.runs import create_followup_run
from keyline_agent.runtime.state import PlanStatus, PlanStep, Run, RunStatus, Session, ToolResult
from keyline_agent.storage.errors import StorageError
from keyline_agent.storage.sqlite import SQLiteStateStore
from keyline_agent.tools.registry import ToolBinding, ToolRegistry
from tests.history_support import TEST_AGENT_SPEC, compaction_turn, fresh_store, history, run_async


@pytest.mark.parametrize("fits_without_compaction", [False, True])
@run_async
async def test_truncated_compaction_preserves_context_and_can_resume(
    tmp_path: Path, fits_without_compaction: bool,
) -> None:
    policy = ContextBudgetPolicy(
        context_window_tokens=9000,
        reserved_output_tokens=500 if fits_without_compaction else 4500,
        pressure_trigger_ratio=0.5,
        protected_recent_tokens=150,
    )
    agent = replace(TEST_AGENT_SPEC, default_budget=policy)
    session = Session(workspace=tmp_path)
    store = fresh_store(tmp_path, session)
    run = Run(session_id=session.session_id, agent_spec_id=agent.spec_id)
    goal = "HEAD " + "original " * 1800 + " TAIL"
    truncated = ModelTurn(
        ({"type": "text", "text": '{"working_memory": "interrupted'},),
        stop_reason="max_tokens", usage=ModelUsage(6100, 300, 0, 0),
    )
    done = ModelTurn(({"type": "text", "text": "Done"},), stop_reason="end_turn")
    model = ScriptedModel([truncated, truncated] + ([done] if fits_without_compaction else []))
    diagnostics: list[str] = []
    await start_run(
        session, run, model, ToolRegistry(), request=goal, store=store,
        agent_spec=agent, emit=diagnostics.append,
    )
    initial, retry, *ordinary = model.contexts
    assert initial.max_tokens is not None and 0 < initial.max_tokens <= 9000
    assert retry.max_tokens is not None and 0 < retry.max_tokens <= initial.max_tokens
    assert initial.system_prompt == retry.system_prompt
    assert initial.messages == retry.messages[:-1]
    assert "proposal was truncated" in retry.messages[-1].content[0]["text"]
    assert sum("output_tokens=300" in line for line in diagnostics) == 2
    saved = store.load_context_checkpoint(run.context_scope_id)
    assert saved is not None and saved.compaction is None
    assert history(store, session)[0].content[0]["text"] == goal

    if fits_without_compaction:
        assert run.status is RunStatus.COMPLETED and run.model_turns == 1
        (request,) = ordinary
        assert request.max_tokens is None
        assert request.messages == tuple(history(store, session)[:-1])
        return

    assert run.status is RunStatus.PAUSED and run.model_turns == 0
    assert run.error == "Compaction output truncated after retries"
    assert len(history(store, session)) == 1
    reopened = SQLiteStateStore(store.database_path)
    restored_session = reopened.load_session(session.session_id)
    restored = reopened.load_run(run.run_id)
    resume_paused_run(restored_session, restored, store=reopened)
    model = ScriptedModel([truncated, compaction_turn("Original history"), done])
    await resume_run(
        restored_session, restored, model, ToolRegistry(), store=reopened, agent_spec=agent,
    )
    assert model.contexts[:2] == [initial, retry]
    assert model.contexts[2].max_tokens is None
    assert "Original history" in str(model.contexts[2].messages)
    assert restored.status is RunStatus.COMPLETED and restored.model_turns == 1
    assert restored.error is None
    committed = reopened.load_context_checkpoint(run.context_scope_id)
    assert committed is not None and committed.compaction is not None
    assert committed.compaction.working_memory == "Original history"
    assert len(history(reopened, restored_session)) == 2


@run_async
async def test_resume_after_compaction_uses_the_saved_view_and_full_transcript(
    tmp_path: Path,
) -> None:
    policy = ContextBudgetPolicy(
        context_window_tokens=6500,
        reserved_output_tokens=500,
        pressure_trigger_ratio=0.09,
        protected_recent_tokens=170,
    )
    agent = replace(TEST_AGENT_SPEC, default_budget=policy)
    session = Session(workspace=tmp_path)
    store = fresh_store(tmp_path, session)
    goal = "HEAD " + "original " * 130 + " TAIL"
    run = Run(session_id=session.session_id, agent_spec_id=agent.spec_id)
    run.plan = [PlanStep("Verify the checkpoint", PlanStatus.IN_PROGRESS)]
    original = ModelMessage("user", ({"type": "text", "text": goal},), run.run_id)

    class InterruptBeforeReply(ScriptedModel):
        async def complete(
            self, context: ModelContext, tools: tuple[ToolDefinition, ...],
        ) -> ModelTurn:
            if self.contexts:
                self.contexts.append(context)
                saved = store.load_context_checkpoint(run.context_scope_id)
                assert saved is not None and saved.compaction is not None
                raise asyncio.CancelledError
            return await super().complete(context, tools)

    manager = AgentContextManager(policy)
    model = InterruptBeforeReply([compaction_turn("Earlier original history", state="Checkpoint")])
    with pytest.raises(asyncio.CancelledError):
        await start_run(
            session, run, model, ToolRegistry(), request=goal, store=store, agent_spec=agent,
            context_manager=manager,
        )
    assert run.model_turns == 0
    assert history(store, session) == [original]
    checkpoint = store.load_context_checkpoint(run.context_scope_id)
    assert checkpoint is not None
    assert checkpoint.compaction is not None
    assert checkpoint.compaction.handoff_at == 1
    assert checkpoint.compaction.plan_snapshot == tuple(run.plan)
    assert checkpoint.compaction.plan_run_id == run.run_id
    assert checkpoint.compaction.truncation is not None
    assert checkpoint.token_measurement is None
    normal_request = model.contexts[1]
    assert "[... middle compacted ...]" in normal_request.messages[1].content[0]["text"]
    assert normal_request.messages[-2].role == "assistant"
    assert normal_request.messages[-1].role == "user"
    # Even above the trigger, a resumed request does not compact the same transcript twice.
    assert manager.measure_pressure(
        session, run, (), instructions=agent.instructions,
    ) >= policy.pressure_trigger_tokens

    reopened = SQLiteStateStore(store.database_path)
    restarted_session = reopened.load_session(session.session_id)
    restarted = reopened.load_run(run.run_id)
    assert restarted.status is RunStatus.RUNNING
    assert restarted.plan == run.plan
    done = ModelTurn(({"type": "text", "text": "Done"},), stop_reason="end_turn")
    resumed_model = ScriptedModel([done])
    await resume_run(
        restarted_session, restarted, resumed_model, ToolRegistry(), store=reopened,
        agent_spec=agent,
    )
    assert restarted.status is RunStatus.COMPLETED
    assert restarted.model_turns == 1
    assert resumed_model.contexts == [normal_request]
    assert reopened.load_context_checkpoint(run.context_scope_id) == checkpoint
    assert history(reopened, restarted_session) == [
        original, ModelMessage("assistant", done.content, run.run_id),
    ]
    followup = create_followup_run(restarted_session, reopened.list_runs(session.session_id))
    next_model = ScriptedModel([done])
    await start_run(
        restarted_session, followup, next_model, ToolRegistry(),
        request="Another task", store=reopened, agent_spec=agent,
        # Use the default large budget to observe the inherited snapshot before new compaction.
        context_manager=AgentContextManager(),
    )
    assert followup.plan == reopened.load_run(followup.run_id).plan == []
    assert next_model.contexts[0].messages[:len(normal_request.messages)] == normal_request.messages
    assert next_model.contexts[0].system_prompt == normal_request.system_prompt
    boundary = next_model.contexts[0].messages[-1].content[0]["text"]
    assert "starts a new task with no plan" in boundary
    assert reopened.initial_request(followup.run_id) == "Another task"


@run_async
async def test_compacted_multi_tool_turn_then_wait_and_resume(tmp_path: Path) -> None:
    session = Session(workspace=tmp_path)
    run = Run(session_id=session.session_id, agent_spec_id="test")
    store = fresh_store(tmp_path, session)
    output = "recorded evidence " * 480
    registry = ToolRegistry()
    registry.register(ToolBinding(
        ToolDefinition("probe", "Collect evidence", {"type": "object"}),
        lambda _, args: ToolResult(
            ok=args["ok"], stdout=output if args["ok"] else "",
            stderr="" if args["ok"] else output,
        ),
    ))
    policy = ContextBudgetPolicy(
        context_window_tokens=16_000, reserved_output_tokens=1000,
        pressure_trigger_ratio=0.35, protected_recent_tokens=200,
    )
    spec = replace(
        TEST_AGENT_SPEC, default_budget=policy, allowed_tools=frozenset({"probe", "wait_for_text"}),
    )
    first = ScriptedModel([
        ModelTurn(
            (
                {"type": "tool_use", "id": "ok", "name": "probe", "input": {"ok": True}},
                {"type": "tool_use", "id": "error", "name": "probe", "input": {"ok": False}},
            ),
            (ToolCall("ok", "probe", {"ok": True}), ToolCall("error", "probe", {"ok": False})),
            "tool_use",
        ),
        compaction_turn("First probe succeeded. Second probe failed.", state="Ready to ask"),
        ModelTurn(
            ({"type": "tool_use", "id": "ask", "name": "wait_for_text",
              "input": {"prompt": "Continue?"}},),
            (ToolCall("ask", "wait_for_text", {"prompt": "Continue?"}),),
            "tool_use",
        ),
    ])
    await start_run(
        session, run, first, registry,
        request="Collect evidence", store=store, agent_spec=spec,
    )
    assert run.status is RunStatus.WAITING
    assert run.model_turns == 2
    original = tuple(store.read_messages(run.context_scope_id))
    source = json.loads(first.contexts[1].messages[0].content[0]["text"])
    assert source["messages_to_compress"] == [item.message.as_dict() for item in original[:3]]
    results = original[2].message.content
    assert [block["is_error"] for block in results] == [False, True]
    assert all(output in block["content"] for block in results)

    reopened = SQLiteStateStore(store.database_path)
    restored_session = reopened.load_session(session.session_id)
    restored_run = reopened.load_run(run.run_id)
    receipt = resolve_text_dependency(
        restored_session, restored_run, restored_run.open_dependencies()[0].dependency_id, "yes",
    )
    done = ModelTurn(({"type": "text", "text": "Done"},), stop_reason="end_turn")
    second = ScriptedModel([done])
    await continue_run(
        restored_session, restored_run, second, registry, store=reopened,
        agent_spec=spec, pending_messages=(receipt,),
    )
    assert restored_run.status is RunStatus.COMPLETED
    expected = (*first.contexts[2].messages, *(item.message for item in original[3:]), receipt)
    assert second.contexts[0].messages == expected
    assert original[3].message.content[0]["id"] == original[4].message.content[0]["tool_use_id"]
    assert tuple(reopened.read_messages(run.context_scope_id, 0, len(original))) == original


@pytest.mark.parametrize("interrupt", ["model_request", "checkpoint_write"])
@run_async
async def test_followup_recovers_two_compactions_after_interrupted_replacement(
    tmp_path: Path, interrupt: str,
) -> None:
    policy = ContextBudgetPolicy(
        context_window_tokens=6500, reserved_output_tokens=500,
        pressure_trigger_ratio=0.135, protected_recent_tokens=170,
    )
    agent = replace(TEST_AGENT_SPEC, default_budget=policy, allowed_tools=frozenset())
    registry = ToolRegistry()
    session = Session(workspace=tmp_path)
    store = fresh_store(tmp_path, session)
    first_run = Run(
        session_id=session.session_id, agent_spec_id=agent.spec_id,
    )
    done = ModelTurn(({"type": "text", "text": "Done"},), stop_reason="end_turn")
    first_model = ScriptedModel([compaction_turn("First memory", state="First handoff"), done])
    first_request = "FIRST HEAD " + "x" * 850 + " FIRST MIDDLE " + "y" * 850 + " FIRST TAIL"
    await start_run(
        session, first_run, first_model, registry,
        request=first_request, store=store, agent_spec=agent,
    )
    assert first_run.status is RunStatus.COMPLETED
    scope_id = first_run.context_scope_id
    old_checkpoint = store.load_context_checkpoint(scope_id)
    assert old_checkpoint is not None and old_checkpoint.compaction is not None
    assert old_checkpoint.compaction.handoff_at == 1
    assert old_checkpoint.compaction.truncation is not None

    store = SQLiteStateStore(store.database_path)
    session = store.load_session(session.session_id)
    second_run = create_followup_run(
        session, store.list_runs(session.session_id),
    )
    assert second_run.previous_run_id == first_run.run_id
    rolled = compaction_turn("Rolled memory", state="Second handoff")

    class InterruptDuringModel(ScriptedModel):
        async def complete(
            self, context: ModelContext, tools: tuple[ToolDefinition, ...],
        ) -> ModelTurn:
            self.contexts.append(context)
            raise asyncio.CancelledError

    if interrupt == "model_request":
        interrupted: ScriptedModel = InterruptDuringModel([])
        error: type[BaseException] = asyncio.CancelledError
    else:
        interrupted = ScriptedModel([rolled])
        error = StorageError
        with sqlite3.connect(store.database_path) as connection:
            connection.execute("""
                CREATE TRIGGER interrupt_checkpoint AFTER UPDATE ON context_checkpoints
                BEGIN SELECT RAISE(ABORT, 'interrupted checkpoint'); END
            """)

    second_request = "SECOND HEAD " + "a" * 850 + " SECOND MIDDLE " + "b" * 850 + " SECOND TAIL"
    with pytest.raises(error):
        await start_run(
            session, second_run, interrupted, registry,
            request=second_request, store=store, agent_spec=agent,
        )
    assert len(interrupted.contexts) == 1
    store = SQLiteStateStore(store.database_path)
    session = store.load_session(session.session_id)
    second_run = store.load_run(second_run.run_id)
    assert second_run.status is RunStatus.RUNNING and second_run.model_turns == 0
    assert store.load_context_checkpoint(scope_id) == old_checkpoint
    raw_at_interrupt = tuple(store.read_messages(scope_id))
    assert len(raw_at_interrupt) == 4
    assert raw_at_interrupt[-2].message.content[0]["text"] == second_request
    assert "starts a new task" in raw_at_interrupt[-1].message.content[0]["text"]
    if interrupt == "checkpoint_write":
        with sqlite3.connect(store.database_path) as connection:
            connection.execute("DROP TRIGGER interrupt_checkpoint")

    resumed = ScriptedModel([rolled, done])
    await resume_run(session, second_run, resumed, registry, store=store, agent_spec=agent)
    assert second_run.status is RunStatus.COMPLETED
    assert resumed.contexts[0] == interrupted.contexts[0]
    request = json.loads(resumed.contexts[0].messages[0].content[0]["text"])
    assert request["old_working_memory"] == "First memory"
    assert request["old_handoff"]["current_state"] == "First handoff"
    first_clipped = first_model.contexts[1].messages[1]
    assert request["messages_to_compress"][0] == first_clipped.as_dict()
    assert "FIRST MIDDLE" not in first_clipped.content[0]["text"]

    store = SQLiteStateStore(store.database_path)
    session = store.load_session(session.session_id)
    saved = store.load_context_checkpoint(scope_id)
    assert saved is not None and saved.compaction is not None
    assert saved.revision == old_checkpoint.revision + 1
    assert saved.compaction.working_memory == "Rolled memory"
    assert saved.compaction.handoff.current_state == "Second handoff"
    assert saved.compaction.retained_from == 2 and saved.compaction.handoff_at == 4
    assert saved.compaction.truncation is not None

    third_run = create_followup_run(session, store.list_runs(session.session_id))
    third_model = ScriptedModel([done])
    third_request = "Next task"
    await start_run(
        session, third_run, third_model, registry,
        request=third_request, store=store, agent_spec=agent,
    )
    assert third_run.previous_run_id == second_run.run_id
    second_reply = ModelMessage("assistant", done.content, second_run.run_id)
    third_prompt = ModelMessage(
        "user", ({"type": "text", "text": third_request},), third_run.run_id,
    )
    third_boundary = third_model.contexts[0].messages[-1]
    assert third_boundary.run_id == third_run.run_id
    assert "starts a new task" in third_boundary.content[0]["text"]
    assert third_model.contexts[0].messages == (
        *resumed.contexts[1].messages, second_reply, third_prompt, third_boundary,
    )
    assert store.load_context_checkpoint(scope_id) == saved
    raw = tuple(store.read_messages(scope_id))
    assert raw[:4] == raw_at_interrupt
    assert [entry.sequence for entry in raw] == list(range(8))
    assert [entry.message.run_id for entry in raw] == [
        first_run.run_id, first_run.run_id,
        second_run.run_id, second_run.run_id, second_run.run_id,
        third_run.run_id, third_run.run_id, third_run.run_id,
    ]
    assert [entry.message.content[0]["text"] for entry in raw] == [
        first_request, "Done",
        second_request, raw_at_interrupt[-1].message.content[0]["text"], "Done",
        third_request, third_boundary.content[0]["text"], "Done",
    ]
