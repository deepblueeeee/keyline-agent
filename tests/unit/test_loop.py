import sys
from pathlib import Path

import pytest

import keyline_agent.runtime.loop as runtime_loop
from keyline_agent.context import SequencedMessage
from keyline_agent.inputs import EphemeralSecretStore
from keyline_agent.models.errors import ModelProtocolError, ModelProviderError
from keyline_agent.models.protocol import ModelMessage, ModelTurn, ToolCall
from keyline_agent.models.scripted import ScriptedModel
from keyline_agent.runtime.dependencies import resolve_text_dependency
from keyline_agent.runtime.errors import UserCancelledError
from keyline_agent.runtime.loop import continue_run, start_run
from keyline_agent.runtime.persistence import RunStore
from keyline_agent.runtime.recovery import resume_paused_run, resume_run
from keyline_agent.runtime.runs import create_followup_run
from keyline_agent.runtime.secret_dependencies import resolve_secret_dependency
from keyline_agent.runtime.state import (
    DependencyKind,
    DependencyStatus,
    Run,
    RunStatus,
    Session,
)
from keyline_agent.storage.errors import StorageError
from keyline_agent.storage.sqlite import SQLiteStateStore
from keyline_agent.tools import create_default_registry
from keyline_agent.tools.secret_command import SecretCommandRunner
from tests.history_support import TEST_AGENT_SPEC, fresh_store, history, run_async


def tool_turn(*calls: ToolCall) -> ModelTurn:
    return ModelTurn(
        content=tuple(
            {
                "type": "tool_use",
                "id": call.id,
                "name": call.name,
                "input": call.arguments,
            }
            for call in calls
        ),
        tool_calls=calls,
        stop_reason="tool_use",
    )


def final_turn(text: str = "done") -> ModelTurn:
    return ModelTurn(
        content=({"type": "text", "text": text},),
        stop_reason="end_turn",
    )


def _session_run(
    tmp_path: Path, *, max_steps: int = 0
) -> tuple[Session, Run, RunStore]:
    session = Session(workspace=tmp_path)
    run = Run(
        session_id=session.session_id,
        model_name="scripted",
        max_steps=max_steps,
        agent_spec_id="test",
    )
    return session, run, fresh_store(tmp_path, session)


class _FailingMessageStore(SQLiteStateStore):
    def checkpoint_run(
        self,
        session: Session,
        run: Run,
        messages: tuple[ModelMessage, ...] = (),
    ) -> tuple[SequencedMessage, ...]:
        if messages:
            raise StorageError("checkpoint unavailable")
        return super().checkpoint_run(session, run, messages)


class _FailingIngress:
    def ingest_messages(
        self,
        _run: Run,
        _messages: tuple[SequencedMessage, ...],
    ) -> None:
        raise RuntimeError("view ingress failed")


def test_checkpoint_clears_committed_pending_before_view_ingress(tmp_path: Path) -> None:
    session, run, store = _session_run(tmp_path)
    store.create_run(session, run, (
        ModelMessage("user", ({"type": "text", "text": "initial"},), run.run_id),
    ))
    pending = [
        ModelMessage(
            role="user",
            content=({"type": "text", "text": "persist once"},),
            run_id=run.run_id,
        )
    ]

    with pytest.raises(RuntimeError, match="view ingress failed"):
        runtime_loop._checkpoint(
            session,
            run,
            store,
            _FailingIngress(),  # type: ignore[arg-type]
            pending,
        )

    assert pending == []
    assert store.message_count(run.context_scope_id) == 2


@run_async
async def test_multiple_tools_execute_in_order_and_results_return_to_model(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("needle", encoding="utf-8")
    model = ScriptedModel(
        [
            tool_turn(
                ToolCall("read", "read_file", {"path": "a.txt"}),
                ToolCall("write", "write_file", {"path": "b.txt", "content": "new"}),
            ),
            final_turn("finished"),
        ]
    )
    session, run, store = _session_run(tmp_path)

    await start_run(
        session,
        run,
        model,
        create_default_registry(lambda _cwd, _argv: True),
        request="copy knowledge",
        store=store,
        agent_spec=TEST_AGENT_SPEC,
    )

    assert run.status is RunStatus.COMPLETED
    assert [tool_run.tool_name for tool_run in run.tool_runs] == [
        "read_file",
        "write_file",
    ]
    tool_results = model.contexts[1].messages[-1].content
    assert [block["tool_use_id"] for block in tool_results] == ["read", "write"]
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "new"


@pytest.mark.parametrize("name", ["bash", "not_registered"])
@run_async
async def test_unknown_tool_is_structured_failure_and_loop_can_finish(
    tmp_path: Path, name: str,
) -> None:
    model = ScriptedModel(
        [
            tool_turn(
                ToolCall("missing", name, {}),
                ToolCall("write", "write_file", {"path": "wrong.txt", "content": "bad"}),
            ),
            tool_turn(ToolCall("corrected", "write_file", {"path": "right.txt", "content": "ok"})),
            final_turn(),
        ]
    )
    session, run, store = _session_run(tmp_path)

    await start_run(
        session,
        run,
        model,
        create_default_registry(lambda _cwd, _argv: True),
        request="recover",
        store=store,
        agent_spec=TEST_AGENT_SPEC,
    )

    assert run.status is RunStatus.COMPLETED
    results = model.contexts[1].messages[-1].content
    assert [block["tool_use_id"] for block in results] == ["missing", "write"]
    assert all(block["is_error"] and f"Unavailable tools: {name}" in block["content"]
               for block in results)
    assert history(store, session)[2].content == results
    assert not (tmp_path / "wrong.txt").exists()
    assert (tmp_path / "right.txt").read_text() == "ok"
    assert [tool.tool_call_id for tool in run.tool_runs] == ["corrected"]


@run_async
async def test_mismatched_tool_blocks_fail_run(tmp_path: Path) -> None:
    bad_turn = ModelTurn(
        content=({"type": "tool_use", "id": "a", "name": "read_file", "input": {}},),
        tool_calls=(ToolCall("b", "read_file", {}),),
        stop_reason="tool_use",
    )
    session, run, store = _session_run(tmp_path)

    with pytest.raises(ModelProtocolError):
        await start_run(
            session,
            run,
            ScriptedModel([bad_turn]),
            create_default_registry(lambda _cwd, _argv: True),
            request="bad",
            store=store,
            agent_spec=TEST_AGENT_SPEC,
        )

    assert run.status is RunStatus.FAILED


@run_async
async def test_script_exhaustion_fails_run(tmp_path: Path) -> None:
    session, run, store = _session_run(tmp_path)

    with pytest.raises(ModelProviderError):
        await start_run(
            session,
            run,
            ScriptedModel([]),
            create_default_registry(lambda _cwd, _argv: True),
            request="bad",
            store=store,
            agent_spec=TEST_AGENT_SPEC,
        )

    assert run.status is RunStatus.FAILED


@run_async
async def test_step_limit_is_owned_by_run(tmp_path: Path) -> None:
    session, run, store = _session_run(tmp_path, max_steps=1)
    model = ScriptedModel(
        [
            tool_turn(
                ToolCall(
                    "search",
                    "search_files",
                    {"query": "missing", "path": "."},
                )
            )
        ]
    )

    registry = create_default_registry(lambda _cwd, _argv: True)
    await start_run(
        session, run, model, registry,
        request="too long", store=store, agent_spec=TEST_AGENT_SPEC,
    )
    restored = store.load_run(run.run_id)
    assert restored.status is RunStatus.PAUSED
    assert restored.error is None
    original = tuple(store.read_messages(run.context_scope_id))

    resume_paused_run(session, restored, max_steps=2, store=store)
    restored = store.load_run(run.run_id)
    assert restored.status is RunStatus.RUNNING
    await resume_run(
        session, restored, ScriptedModel([final_turn()]), registry,
        store=store, agent_spec=TEST_AGENT_SPEC,
    )
    completed = store.load_run(run.run_id)
    assert completed.status is RunStatus.COMPLETED
    assert completed.model_turns == 2
    assert [tool.tool_call_id for tool in completed.tool_runs] == ["search"]
    assert tuple(store.read_messages(run.context_scope_id))[:-1] == original


@run_async
async def test_run_has_no_default_turn_limit(tmp_path: Path) -> None:
    session = Session(tmp_path)
    run = Run(session.session_id, TEST_AGENT_SPEC.spec_id)
    store = fresh_store(tmp_path, session)
    (tmp_path / "source.txt").write_text("example")
    read = tool_turn(ToolCall("read", "read_file", {"path": "source.txt"}))

    await start_run(
        session, run, ScriptedModel([read] * 51 + [final_turn()]),
        create_default_registry(lambda _cwd, _argv: True),
        request="Read, then finish", store=store, agent_spec=TEST_AGENT_SPEC,
    )

    saved = store.load_run(run.run_id)
    assert saved.status is RunStatus.COMPLETED
    assert saved.max_steps == 0 and saved.model_turns == 52


@run_async
async def test_simple_run_can_edit_and_validate_without_a_plan(tmp_path: Path) -> None:
    (tmp_path / "value.txt").write_text("old", encoding="utf-8")
    session, run, store = _session_run(tmp_path)
    model = ScriptedModel(
        [
            tool_turn(ToolCall("read", "read_file", {"path": "value.txt"})),
            tool_turn(
                ToolCall(
                    "write",
                    "write_file",
                    {"path": "value.txt", "content": "new"},
                )
            ),
            tool_turn(
                ToolCall(
                    "test",
                    "run_tests",
                    {
                        "argv": [
                            sys.executable,
                            "-c",
                            "assert open('value.txt').read() == 'new'",
                        ]
                    },
                )
            ),
            final_turn("updated and verified"),
        ]
    )

    await start_run(
        session,
        run,
        model,
        create_default_registry(lambda _cwd, _argv: True),
        request="replace one value",
        store=store,
        agent_spec=TEST_AGENT_SPEC,
    )

    assert run.status is RunStatus.COMPLETED
    assert run.plan == []
    assert (tmp_path / "value.txt").read_text(encoding="utf-8") == "new"
    assert run.tool_runs[-1].result is not None
    assert run.tool_runs[-1].result.ok


@run_async
async def test_plan_tool_describes_adaptive_planning(tmp_path: Path) -> None:
    session, run, store = _session_run(tmp_path)
    model = ScriptedModel([final_turn()])

    await start_run(
        session,
        run,
        model,
        create_default_registry(lambda _cwd, _argv: True),
        request="small request",
        store=store,
        agent_spec=TEST_AGENT_SPEC,
    )

    plan_tool = next(tool for tool in model.tool_sets[0] if tool.name == "update_plan")
    assert "non-trivial, multi-step work" in plan_tool.description
    assert "Do not call this tool for simple work" in plan_tool.description


@run_async
async def test_cancelled_tool_closes_protocol_before_run_terminates(tmp_path: Path) -> None:
    def cancel(_cwd: Path, _argv: tuple[str, ...]) -> bool:
        raise UserCancelledError("cancelled")

    session, run, store = _session_run(tmp_path)
    model = ScriptedModel(
        [tool_turn(ToolCall("shell", "run_shell", {"argv": ["true"]}))]
    )

    with pytest.raises(UserCancelledError):
        await start_run(
            session, run, model, create_default_registry(cancel),
            request="cancel",
            store=store, agent_spec=TEST_AGENT_SPEC,
        )

    assert run.status is RunStatus.CANCELLED
    result = history(store, session)[-1].content[0]
    assert result["type"] == "tool_result"
    assert result["tool_use_id"] == "shell"
    assert result["is_error"] is True


@run_async
async def test_interrupted_multi_tool_turn_closes_every_call(tmp_path: Path) -> None:
    def cancel(_cwd: Path, _argv: tuple[str, ...]) -> bool:
        raise UserCancelledError("cancelled")

    session, run, store = _session_run(tmp_path)
    calls = (
        ToolCall("write-a", "write_file", {"path": "a.txt", "content": "done"}),
        ToolCall("shell", "run_shell", {"argv": ["true"]}),
        ToolCall("write-b", "write_file", {"path": "b.txt", "content": "skipped"}),
    )

    with pytest.raises(UserCancelledError):
        await start_run(
            session,
            run,
            ScriptedModel([tool_turn(*calls)]),
            create_default_registry(cancel),
            request="several tools",
            store=store,
            agent_spec=TEST_AGENT_SPEC,
        )

    results = history(store, session)[-1].content
    assert [block["tool_use_id"] for block in results] == [
        "write-a",
        "shell",
        "write-b",
    ]
    assert results[0]["is_error"] is False
    assert results[1]["is_error"] is True
    assert results[2]["is_error"] is True
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "done"
    assert not (tmp_path / "b.txt").exists()


@run_async
async def test_followup_run_receives_complete_prior_protocol_history(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("value", encoding="utf-8")
    session, first, store = _session_run(tmp_path)
    first_model = ScriptedModel(
        [
            ModelTurn(
                content=(
                    {"type": "thinking", "thinking": "read first"},
                    {
                        "type": "tool_use",
                        "id": "read",
                        "name": "read_file",
                        "input": {"path": "a.txt"},
                    },
                ),
                tool_calls=(ToolCall("read", "read_file", {"path": "a.txt"}),),
                stop_reason="tool_use",
            ),
            final_turn("first complete"),
        ]
    )
    registry = create_default_registry(lambda _cwd, _argv: True)
    await start_run(
        session, first, first_model, registry,
        request="inspect", store=store, agent_spec=TEST_AGENT_SPEC
    )
    second = create_followup_run(session, [first])
    second_model = ScriptedModel([final_turn("second complete")])

    await start_run(
        session, second, second_model, registry,
        request="continue", store=store, agent_spec=TEST_AGENT_SPEC
    )

    messages = second_model.contexts[0].messages
    assert [message.run_id for message in messages] == [
        first.run_id,
        first.run_id,
        first.run_id,
        first.run_id,
        second.run_id,
        second.run_id,
    ]
    assert messages[1].content[0]["type"] == "thinking"
    assert messages[1].content[1]["id"] == "read"
    assert messages[2].content[0]["tool_use_id"] == "read"
    assert messages[3].content[0]["text"] == "first complete"


@run_async
async def test_text_dependency_closes_tool_call_before_continuation(tmp_path: Path) -> None:
    wait_turn = ModelTurn(
        content=(
            {"type": "thinking", "thinking": "The repository cannot answer this."},
            {
                "type": "tool_use",
                "id": "ask-color",
                "name": "ask_user",
                "input": {"prompt": "Which color should the button use?"},
            },
        ),
        tool_calls=(
            ToolCall(
                "ask-color",
                "ask_user",
                {"prompt": "Which color should the button use?"},
            ),
        ),
        stop_reason="tool_use",
    )
    session, run, store = _session_run(tmp_path)
    first_model = ScriptedModel([wait_turn])

    await start_run(
        session,
        run,
        first_model,
        create_default_registry(lambda _cwd, _argv: True),
        request="style the button",
        store=store,
        agent_spec=TEST_AGENT_SPEC,
    )

    assert run.status is RunStatus.WAITING
    assert run.dependencies[0].status is DependencyStatus.OPEN
    immediate_result = history(store, session)[-1].content[0]
    assert immediate_result["type"] == "tool_result"
    assert immediate_result["tool_use_id"] == "ask-color"
    assert immediate_result["is_error"] is False
    assert "Waiting for user input" in immediate_result["content"]
    assert run.dependencies[0].dependency_id not in immediate_result["content"]
    wait_tool = next(tool for tool in first_model.tool_sets[0] if tool.name == "ask_user")
    assert wait_tool.input_schema["required"] == ["prompt"]
    assert "API keys" in wait_tool.description

    resumed_session = store.load_session(session.session_id)
    resumed_run = store.load_run(run.run_id)
    continuation = resolve_text_dependency(
        resumed_session,
        resumed_run,
        resumed_run.dependencies[0].dependency_id,
        "navy",
    )
    second_model = ScriptedModel([final_turn("used navy")])
    await continue_run(
        resumed_session,
        resumed_run,
        second_model,
        create_default_registry(lambda _cwd, _argv: True),
        store=store,
        pending_messages=(continuation,),
        agent_spec=TEST_AGENT_SPEC,
    )

    context = second_model.contexts[0]
    assert context.messages[-3].content[0]["thinking"] == (
        "The repository cannot answer this."
    )
    assert context.messages[-2].content[0]["tool_use_id"] == "ask-color"
    continuation = context.messages[-1].content[0]
    assert continuation["type"] == "text"
    assert "navy" in continuation["text"]
    assert resumed_run.dependencies[0].prompt in continuation["text"]
    assert resumed_run.dependencies[0].dependency_id not in continuation["text"]
    assert sum(
        block.get("tool_use_id") == "ask-color"
        for message in context.messages
        for block in message.content
    ) == 1
    assert resumed_run.status is RunStatus.COMPLETED
    assert store.load_run(run.run_id).final_summary == "used navy"


@run_async
async def test_multiple_waits_resume_only_after_every_dependency_is_resolved(
    tmp_path: Path,
) -> None:
    calls = (
        ToolCall("ask-color", "ask_user", {"prompt": "Which color?"}),
        ToolCall(
            "ask-key",
            "request_secret",
            {
                "prompt": "Integration key?",
                "purpose": "run a local test",
                "environment_variable": "TEST_API_KEY",
            },
        ),
        ToolCall("ask-size", "ask_user", {"prompt": "Which size?"}),
    )
    session, run, store = _session_run(tmp_path)
    secret_store = EphemeralSecretStore()
    runner = SecretCommandRunner(
        secret_store.consumer(), lambda _cwd, _argv: True
    )
    await start_run(
        session,
        run,
        ScriptedModel([tool_turn(*calls)]),
        create_default_registry(lambda _cwd, _argv: True),
        request="configure the test",
        store=store,
        agent_spec=TEST_AGENT_SPEC,
    )

    assert run.status is RunStatus.WAITING
    assert [dependency.kind for dependency in run.dependencies] == [
        DependencyKind.TEXT,
        DependencyKind.SECRET,
        DependencyKind.TEXT,
    ]
    assert [block["tool_use_id"] for block in history(store, session)[-1].content] == [
        call.id for call in calls
    ]
    assert all(not block["is_error"] for block in history(store, session)[-1].content)

    loaded_session = store.load_session(session.session_id)
    loaded_run = store.load_run(run.run_id)
    first_answer = resolve_text_dependency(
        loaded_session, loaded_run, loaded_run.dependencies[0].dependency_id, "navy"
    )
    assert loaded_run.status is RunStatus.WAITING
    await continue_run(
        loaded_session,
        loaded_run,
        ScriptedModel([]),
        create_default_registry(lambda _cwd, _argv: True),
        store=store,
        pending_messages=(first_answer,),
        agent_spec=TEST_AGENT_SPEC,
    )
    assert store.load_run(run.run_id).status is RunStatus.WAITING
    assert len(store.load_run(run.run_id).open_dependencies()) == 2

    key_value = "multi-wait-canary"
    loaded_run = store.load_run(run.run_id)
    key_answer = resolve_secret_dependency(
        loaded_session,
        loaded_run,
        loaded_run.dependencies[1].dependency_id,
        key_value,
        secret_store.writer(),
    )
    assert loaded_run.status is RunStatus.WAITING
    await continue_run(
        loaded_session,
        loaded_run,
        ScriptedModel([]),
        create_default_registry(lambda _cwd, _argv: True),
        store=store,
        pending_messages=(key_answer,),
        secret_command_runner=runner,
        agent_spec=TEST_AGENT_SPEC,
    )
    assert key_value.encode() not in store.database_path.read_bytes()
    assert len(store.load_run(run.run_id).open_dependencies()) == 1

    loaded_run = store.load_run(run.run_id)
    last_answer = resolve_text_dependency(
        loaded_session, loaded_run, loaded_run.dependencies[2].dependency_id, "large"
    )
    assert loaded_run.status is RunStatus.RUNNING
    final_model = ScriptedModel([final_turn("configured")])
    await continue_run(
        loaded_session,
        loaded_run,
        final_model,
        create_default_registry(lambda _cwd, _argv: True),
        store=store,
        pending_messages=(last_answer,),
        secret_command_runner=runner,
        agent_spec=TEST_AGENT_SPEC,
    )
    assert loaded_run.status is RunStatus.COMPLETED
    assert loaded_run.open_dependencies() == ()
    assert [dependency.status for dependency in loaded_run.dependencies] == [
        DependencyStatus.SATISFIED
    ] * 3
    assert len(final_model.contexts) == 1
    assert all(
        answer in repr(final_model.contexts[0].messages)
        for answer in ("navy", "large")
    )
    assert key_value not in repr(final_model.contexts[0].messages)


@run_async
async def test_invalid_wait_rejects_entire_wait_batch(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            tool_turn(
                ToolCall("valid", "ask_user", {"prompt": "Which color?"}),
                ToolCall("invalid", "ask_user", {"prompt": "  "}),
            ),
            final_turn("recovered"),
        ]
    )
    session, run, store = _session_run(tmp_path)

    await start_run(
        session,
        run,
        model,
        create_default_registry(lambda _cwd, _argv: True),
        request="choose color",
        store=store,
        agent_spec=TEST_AGENT_SPEC,
    )

    assert run.status is RunStatus.COMPLETED
    assert run.dependencies == []
    rejected = model.contexts[1].messages[-1].content
    assert [block["tool_use_id"] for block in rejected] == ["valid", "invalid"]
    assert all(block["is_error"] for block in rejected)


@run_async
async def test_wait_and_resolution_are_checkpointed_before_they_are_reported(
    tmp_path: Path,
) -> None:
    session, run, store = _session_run(tmp_path)
    wait_model = ScriptedModel(
        [tool_turn(ToolCall("ask", "ask_user", {"prompt": "Which color?"}))]
    )
    waiting = "Waiting for text: Which color?"
    resuming = "Input received; resuming run"
    completed = "Run completed"
    notifications: list[tuple[str, RunStatus, DependencyStatus, ModelMessage]] = []

    def emit(message: str) -> None:
        if message in {waiting, resuming, completed}:
            saved = store.load_run(run.run_id)
            notifications.append(
                (message, saved.status, saved.dependencies[0].status, history(store, session)[-1])
            )

    await start_run(
        session,
        run,
        wait_model,
        create_default_registry(lambda _cwd, _argv: True),
        request="choose a color",
        emit=emit,
        store=store,
        agent_spec=TEST_AGENT_SPEC,
    )

    continuation = resolve_text_dependency(
        session, run, run.dependencies[0].dependency_id, "navy"
    )
    await continue_run(
        session,
        run,
        ScriptedModel([final_turn("used navy")]),
        create_default_registry(lambda _cwd, _argv: True),
        emit=emit,
        store=store,
        pending_messages=(continuation,),
        agent_spec=TEST_AGENT_SPEC,
    )

    assert [(message, status, dependency) for message, status, dependency, _ in notifications] == [
        (waiting, RunStatus.WAITING, DependencyStatus.OPEN),
        (resuming, RunStatus.RUNNING, DependencyStatus.SATISFIED),
        (completed, RunStatus.COMPLETED, DependencyStatus.SATISFIED),
    ]
    assert notifications[0][3].content[0]["tool_use_id"] == "ask"
    assert notifications[1][3] == continuation
    assert notifications[2][3].content == final_turn("used navy").content


@run_async
async def test_checkpoint_failure_is_not_reclassified_as_run_failure(tmp_path: Path) -> None:
    events: list[str] = []
    session, run, _unused_store = _session_run(tmp_path)
    store = _FailingMessageStore(tmp_path / "checkpoint-failure.db")
    store.create_session(session)
    model = ScriptedModel(
        [tool_turn(ToolCall("ask", "ask_user", {"prompt": "Which color?"}))]
    )

    with pytest.raises(StorageError, match="checkpoint unavailable"):
        await start_run(
            session,
            run,
            model,
            create_default_registry(lambda _cwd, _argv: True),
            request="choose a color",
            emit=events.append,
            store=store,
            agent_spec=TEST_AGENT_SPEC,
        )

    assert run.status is RunStatus.WAITING
    assert run.error is None
    assert "Waiting for text: Which color?" not in events


@run_async
async def test_mixed_wait_turn_rejects_every_call_without_side_effect(tmp_path: Path) -> None:
    mixed = tool_turn(
        ToolCall("write", "write_file", {"path": "created.txt", "content": "bad"}),
        ToolCall("ask", "ask_user", {"prompt": "Choose?"}),
    )
    model = ScriptedModel([mixed, final_turn("corrected")])
    session, run, store = _session_run(tmp_path)

    await start_run(
        session,
        run,
        model,
        create_default_registry(lambda _cwd, _argv: True),
        request="safe",
        store=store,
        agent_spec=TEST_AGENT_SPEC,
    )

    assert not (tmp_path / "created.txt").exists()
    assert run.status is RunStatus.COMPLETED
    errors = model.contexts[1].messages[-1].content
    assert len(errors) == 2
    assert all(block["is_error"] for block in errors)


@run_async
async def test_model_turn_budget_is_preserved_across_wait(tmp_path: Path) -> None:
    session, run, store = _session_run(tmp_path, max_steps=1)
    model = ScriptedModel(
        [tool_turn(ToolCall("ask", "ask_user", {"prompt": "Choose?"}))]
    )
    await start_run(
        session,
        run,
        model,
        create_default_registry(lambda _cwd, _argv: True),
        request="ask once",
        store=store,
        agent_spec=TEST_AGENT_SPEC,
    )
    resumed_session = store.load_session(session.session_id)
    resumed_run = store.load_run(run.run_id)
    continuation = resolve_text_dependency(
        resumed_session,
        resumed_run,
        resumed_run.dependencies[0].dependency_id,
        "A",
    )

    resumed_model = ScriptedModel([final_turn()])
    await continue_run(
        resumed_session,
        resumed_run,
        resumed_model,
        create_default_registry(lambda _cwd, _argv: True),
        store=store,
        pending_messages=(continuation,),
        agent_spec=TEST_AGENT_SPEC,
    )

    assert resumed_run.status is RunStatus.PAUSED
    assert not resumed_model.contexts
    assert history(store, resumed_session)[-1] == continuation
