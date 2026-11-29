import json
from dataclasses import replace
from pathlib import Path

from keyline_agent.context import ContextBudgetPolicy
from keyline_agent.inputs import EphemeralSecretStore
from keyline_agent.models.protocol import ModelTurn, ToolCall
from keyline_agent.models.scripted import ScriptedModel
from keyline_agent.runtime.dependencies import resolve_text_dependency
from keyline_agent.runtime.loop import continue_run, prepare_run_for_resume, start_run
from keyline_agent.runtime.recovery import resume_run
from keyline_agent.runtime.secret_dependencies import (
    resolve_secret_dependency,
)
from keyline_agent.runtime.state import (
    Dependency,
    DependencyStatus,
    Run,
    RunStatus,
    SecretHandleStatus,
    Session,
)
from keyline_agent.storage.sqlite import SQLiteStateStore
from keyline_agent.tools import create_default_registry
from keyline_agent.tools.secret_command import SecretCommandRunner
from tests.history_support import TEST_AGENT_SPEC, compaction_turn, history, run_async


def _secret_wait_turn() -> ModelTurn:
    call = ToolCall(
        "ask-secret",
        "wait_for_secret",
        {
            "prompt": "Enter the integration key",
            "purpose": "run the integration test",
            "environment_variable": "TEST_API_KEY",
        },
    )
    return ModelTurn(
        content=(
            {
                "type": "tool_use",
                "id": call.id,
                "name": call.name,
                "input": call.arguments,
            },
        ),
        tool_calls=(call,),
        stop_reason="tool_use",
    )


@run_async
async def test_available_secret_is_reissued_after_process_restart(tmp_path: Path) -> None:
    canary = "restart-canary-value"
    state_store = SQLiteStateStore(tmp_path / "state.db")
    first_secret_store = EphemeralSecretStore()
    session = Session(workspace=tmp_path)
    run = Run(session_id=session.session_id, agent_spec_id="test")
    state_store.create_session(session)
    await start_run(
        session,
        run,
        ScriptedModel([_secret_wait_turn()]),
        create_default_registry(lambda _cwd, _argv: True),
        request="Integration evidence " * 170,
        store=state_store,
        agent_spec=TEST_AGENT_SPEC,
    )
    requested_snapshot = state_store.load_run(run.run_id)
    assert requested_snapshot.status is RunStatus.WAITING
    assert requested_snapshot.dependencies[0].status is DependencyStatus.OPEN
    assert requested_snapshot.secret_handles[0].status is SecretHandleStatus.REQUESTED
    original_dependency = run.dependencies[0]
    original_handle = run.secret_handles[0]
    continuation = resolve_secret_dependency(
        session,
        run,
        original_dependency.dependency_id,
        canary,
        first_secret_store.writer(),
    )
    state_store.checkpoint_run(session, run, (continuation,))

    state_store = SQLiteStateStore(state_store.database_path)
    resumed_session = state_store.load_session(session.session_id)
    resumed_run = state_store.load_run(run.run_id)
    empty_process_store = EphemeralSecretStore()
    runner = SecretCommandRunner(
        empty_process_store.consumer(), lambda _cwd, _argv: True
    )

    blocked_model = ScriptedModel([])
    registry = create_default_registry(lambda *_: True)
    await resume_run(
        resumed_session,
        resumed_run,
        blocked_model,
        registry,
        store=state_store,
        agent_spec=TEST_AGENT_SPEC,
        secret_command_runner=runner,
    )

    assert blocked_model.contexts == []
    assert resumed_run.status is RunStatus.WAITING
    assert resumed_run.dependencies[0].status is DependencyStatus.LOST
    assert resumed_run.secret_handles[0].status is SecretHandleStatus.LOST
    assert resumed_run.dependencies[1].status is DependencyStatus.OPEN
    assert resumed_run.secret_handles[1].status is SecretHandleStatus.REQUESTED
    assert resumed_run.secret_handles[1].secret_handle != original_handle.secret_handle
    assert (
        resumed_run.secret_handles[1].dependency_id
        == resumed_run.dependencies[1].dependency_id
    )
    assert canary.encode() not in state_store.database_path.read_bytes()

    loaded_again = state_store.load_run(run.run_id)
    assert loaded_again.secret_handles[0].status is SecretHandleStatus.LOST
    assert loaded_again.secret_handles[1].status is SecretHandleStatus.REQUESTED
    notice = history(state_store, resumed_session)[-1].content[0]["text"]
    assert original_handle.secret_handle in notice and "no longer usable" in notice

    replacement = loaded_again.secret_handles[1]
    receipt = resolve_secret_dependency(
        resumed_session, loaded_again, replacement.dependency_id, canary,
        empty_process_store.writer(),
    )
    resumed_model = ScriptedModel([
        compaction_turn(), ModelTurn(({"type": "text", "text": "Done"},), stop_reason="end_turn"),
    ])
    agent = replace(
        TEST_AGENT_SPEC,
        allowed_tools={"wait_for_secret", "run_command_with_secret"},
        default_budget=ContextBudgetPolicy(pressure_trigger_ratio=0, protected_recent_tokens=300),
    )
    await continue_run(
        resumed_session, loaded_again, resumed_model, registry,
        store=state_store, agent_spec=agent, pending_messages=(receipt,),
        secret_command_runner=runner,
    )
    compressed, normal = resumed_model.contexts
    state = json.loads(compressed.messages[0].content[0]["text"])["runtime_state"]
    assert "dependencies" not in state
    assert state["available_secrets"] == [{
        "secret_handle": replacement.secret_handle,
        "purpose": replacement.purpose,
        "environment_variable": replacement.environment_variable,
    }]
    saved = state_store.load_context_checkpoint(loaded_again.context_scope_id)
    assert saved is not None and saved.compaction is not None
    handoff = saved.compaction.handoff.current_state
    assert replacement.secret_handle in handoff and original_handle.secret_handle not in handoff
    assert handoff in normal.messages[-2].content[0]["text"]
    assert canary not in repr(resumed_model.contexts)


@run_async
async def test_lost_secret_and_existing_text_wait_can_both_be_resolved(
    tmp_path: Path,
) -> None:
    state_store = SQLiteStateStore(tmp_path / "state.db")
    first_secret_store = EphemeralSecretStore()
    session = Session(workspace=tmp_path)
    run = Run(session_id=session.session_id, agent_spec_id="test")
    state_store.create_session(session)
    await start_run(
        session,
        run,
        ScriptedModel([_secret_wait_turn()]),
        create_default_registry(lambda _cwd, _argv: True),
        request="integration",
        store=state_store,
        agent_spec=TEST_AGENT_SPEC,
    )
    secret_answer = resolve_secret_dependency(
        session,
        run,
        run.dependencies[0].dependency_id,
        "restart-canary-value",
        first_secret_store.writer(),
    )
    state_store.checkpoint_run(session, run, (secret_answer,))
    text_dependency = Dependency(tool_call_id="ask-text", prompt="Which color?")
    run.add_dependency(text_dependency)
    run.transition(RunStatus.WAITING)
    state_store.checkpoint_run(session, run)

    resumed_session = state_store.load_session(session.session_id)
    resumed_run = state_store.load_run(run.run_id)
    empty_process_store = EphemeralSecretStore()
    runner = SecretCommandRunner(
        empty_process_store.consumer(), lambda _cwd, _argv: True
    )
    assert prepare_run_for_resume(
        resumed_session, resumed_run, runner, store=state_store
    )
    assert len(resumed_run.open_dependencies()) == 2

    resolve_text_dependency(
        resumed_session, resumed_run, text_dependency.dependency_id, "navy"
    )
    assert resumed_run.status is RunStatus.WAITING
    replacement = resumed_run.open_dependencies()[0]
    resolve_secret_dependency(
        resumed_session,
        resumed_run,
        replacement.dependency_id,
        "replacement-canary-value",
        empty_process_store.writer(),
    )
    assert resumed_run.status is RunStatus.RUNNING
    assert resumed_run.open_dependencies() == ()
