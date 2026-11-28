from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from keyline_agent.artifacts import open_text_artifact
from keyline_agent.config import DeepSeekConfig
from keyline_agent.context import (
    ContextBudgetPolicy,
    ContextPressureError,
    estimate_model_context,
)
from keyline_agent.context.manager import AgentContextManager
from keyline_agent.models.base import ToolDefinition
from keyline_agent.models.protocol import ModelContext, ModelMessage, ModelTurn, ToolCall
from keyline_agent.models.scripted import ScriptedModel
from keyline_agent.runtime.dependencies import resolve_text_dependency
from keyline_agent.runtime.loop import continue_run, start_run
from keyline_agent.runtime.state import Run, RunStatus, Session, ToolResult
from keyline_agent.storage.sqlite import SQLiteStateStore
from keyline_agent.tools.files import read_file
from keyline_agent.tools.registry import ToolBinding, ToolRegistry
from tests.history_support import TEST_AGENT_SPEC, fresh_store, history, ingest, run_async

_HISTORY: dict[str, list[ModelMessage]] = {}


class CharacterTokenEstimator:
    def estimate_text(self, text: str) -> int:
        return len(text)


def test_default_context_budget_reserves_the_full_model_output_limit() -> None:
    assert ContextBudgetPolicy().reserved_output_tokens == DeepSeekConfig().max_tokens == 16_384


def _policy(
    *,
    context_window: int = 100_000,
    trigger: float = 0.8,
    target: float = 0.6,
    recent_messages: int = 2,
    recent_tokens: int = 0,
    ingress_tokens: int = 10_000,
) -> ContextBudgetPolicy:
    return ContextBudgetPolicy(
        context_window_tokens=context_window,
        reserved_output_tokens=0,
        pressure_trigger_ratio=trigger,
        pressure_target_ratio=target,
        protected_recent_messages=recent_messages,
        protected_recent_tokens=recent_tokens,
        max_tool_result_tokens=ingress_tokens,
    )


def _session_run(tmp_path: Path) -> tuple[Session, Run]:
    session = Session(workspace=tmp_path)
    _HISTORY[session.session_id] = []
    run = Run(goal="Keep working", session_id=session.session_id, agent_spec_id="test")
    return session, run


def _messages(session: Session) -> list[ModelMessage]:
    return _HISTORY[session.session_id]


def _build_after_ingress(
    manager: AgentContextManager,
    session: Session,
    run: Run,
) -> ModelContext:
    start = manager.message_count(session.context_scope)
    ingest(manager, session, _messages(session)[start:], start=start)
    return manager.build(session, run)


def _apply_pressure(
    manager: AgentContextManager,
    session: Session,
    run: Run,
    tools: tuple[ToolDefinition, ...] = (),
) -> ModelContext:
    start = manager.message_count(session.context_scope)
    ingest(manager, session, _messages(session)[start:], start=start)
    return manager.prepare(session, run, tools, instructions="")


def _tool_round(
    run_id: str,
    call_id: str,
    tool_name: str,
    content: str,
    *,
    is_error: bool = False,
) -> tuple[ModelMessage, ModelMessage]:
    return (
        ModelMessage(
            "assistant",
            (
                {
                    "type": "tool_use",
                    "id": call_id,
                    "name": tool_name,
                    "input": {"path": "file.py"},
                },
            ),
            run_id,
        ),
        ModelMessage(
            "user",
            (
                {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": content,
                    "is_error": is_error,
                },
            ),
            run_id,
        ),
    )


def test_ingress_externalizes_every_large_result_but_preserves_raw_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEYLINE_HOME", str(tmp_path / "keyline-agent-home"))
    session, run = _session_run(tmp_path)
    successful = "HEAD-success-" + "x" * 1_000 + "-TAIL-success"
    failed = "HEAD-failed-" + "y" * 1_000 + "-TAIL-failed"
    _messages(session).extend(_tool_round(run.run_id, "read", "read_file", successful))
    _messages(session).extend(
        _tool_round(run.run_id, "shell", "run_shell", failed, is_error=True)
    )
    estimator = CharacterTokenEstimator()
    manager = AgentContextManager(
        _policy(recent_messages=8, ingress_tokens=600),
        estimator,
    )

    context = _build_after_ingress(manager, session, run)

    visible_results = [context.messages[1].content[0], context.messages[3].content[0]]
    assert all(
        estimator.estimate_text(json.dumps(block, ensure_ascii=False, separators=(",", ":"))) <= 600
        for block in visible_results
    )
    assert "HEAD-success" not in visible_results[0]["content"]
    assert "HEAD-failed" not in visible_results[1]["content"]
    assert visible_results[0]["is_error"] is False
    assert visible_results[1]["is_error"] is True
    assert "status=success" in visible_results[0]["content"]
    assert "status=failure" in visible_results[1]["content"]
    assert _messages(session)[1].content[0]["content"] == successful
    assert _messages(session)[3].content[0]["content"] == failed
    assert "tool result externalized" in visible_results[0]["content"]
    successful_stream = open_text_artifact(
        visible_results[0]["content"].split("path=", 1)[1].split("]", 1)[0]
    )
    failed_stream = open_text_artifact(
        visible_results[1]["content"].split("path=", 1)[1].split("]", 1)[0]
    )
    assert successful_stream is not None
    assert failed_stream is not None
    with successful_stream, failed_stream:
        assert successful_stream.read() == successful
        assert failed_stream.read() == failed
    assert f"bytes={len(successful.encode('utf-8'))}" in visible_results[0]["content"]
    assert f"characters={len(successful)}" in visible_results[0]["content"]
    assert "lines=1" in visible_results[0]["content"]


def test_recent_boundary_uses_larger_message_or_token_window(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    for index in range(6):
        _messages(session).extend(_tool_round(run.run_id, str(index), "read_file", "x" * 250))
    count_based = AgentContextManager(
        _policy(trigger=0.01, target=0.005, recent_messages=8, recent_tokens=1),
        CharacterTokenEstimator(),
    )
    token_based = AgentContextManager(
        _policy(trigger=0.01, target=0.005, recent_messages=2, recent_tokens=1500),
        CharacterTokenEstimator(),
    )
    for manager in (count_based, token_based):
        ingest(manager, session, _messages(session))
        results = manager.prepare(session, run, (), instructions="").messages[1::2]
        preserved = sum(result.content[0]["content"] == "x" * 250 for result in results)
        if manager is count_based:
            assert preserved == 4
        else:
            assert 1 < preserved < 6


def test_recent_boundary_does_not_split_tool_round(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    _messages(session).extend(_tool_round(run.run_id, "old", "read_file", "old result"))
    _messages(session).extend(_tool_round(run.run_id, "read", "read_file", "result"))
    manager = AgentContextManager(
        _policy(trigger=0.01, target=0.005, recent_messages=1), CharacterTokenEstimator(),
    )
    ingest(manager, session, _messages(session))
    messages = manager.prepare(session, run, (), instructions="").messages
    assert messages[-2:] == tuple(_messages(session)[-2:])
    assert "stale tool result masked" in messages[1].content[0]["content"]


def test_pressure_masks_stale_results_oldest_first_until_target(
    tmp_path: Path,
) -> None:
    session, run = _session_run(tmp_path)
    for index in range(5):
        _messages(session).extend(
            _tool_round(
                run.run_id,
                f"read-{index}",
                "read_file",
                f"result-{index}-" + "x" * 2_000,
            )
        )
    estimator = CharacterTokenEstimator()
    manager = AgentContextManager(
        _policy(
            context_window=16_000,
            trigger=0.65,
            target=0.45,
            recent_messages=2,
        ),
        estimator,
    )

    context = _apply_pressure(manager, session, run)
    masked_sequences = [
        sequence
        for sequence, message in enumerate(context.messages)
        if message.role == "user"
        and message.content[0].get("type") == "tool_result"
        and "stale tool result masked" in message.content[0]["content"]
    ]

    assert masked_sequences == [1, 3, 5]
    assert "stale tool result masked" in context.messages[1].content[0]["content"]
    assert "result-3" in context.messages[7].content[0]["content"]
    assert estimate_model_context(context, (), estimator) <= manager.policy.pressure_target_tokens


def test_stale_candidates_remain_visible_below_pressure_trigger(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    _messages(session).extend(_tool_round(run.run_id, "read", "read_file", "old result"))
    _messages(session).extend(
        ModelMessage("user", ({"type": "text", "text": f"recent-{index}"},), run.run_id)
        for index in range(2)
    )
    manager = AgentContextManager(
        _policy(context_window=100_000, recent_messages=2),
        CharacterTokenEstimator(),
    )

    context = _apply_pressure(manager, session, run)

    assert context.messages[1].content[0]["content"] == "old result"


def test_pressure_measurement_does_not_execute_masking(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    _messages(session).extend(_tool_round(run.run_id, "read", "read_file", "x" * 2_000))
    _messages(session).append(
        ModelMessage("user", ({"type": "text", "text": "z" * 6_000},), run.run_id)
    )
    manager = AgentContextManager(
        _policy(
            context_window=12_000,
            trigger=0.55,
            target=0.25,
            recent_messages=1,
        ),
        CharacterTokenEstimator(),
    )
    ingest(manager, session, _messages(session))

    pressure = manager.measure_pressure(session, run, ())
    before = manager.build(session, run)

    assert pressure >= manager.policy.pressure_trigger_tokens
    assert before.messages[1].content[0]["content"] == "x" * 2_000
    manager.prepare(session, run, (), instructions="")
    assert "stale tool result masked" in manager.build(session, run).messages[1].content[0][
        "content"
    ]


def test_tool_schemas_contribute_to_pressure(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    manager = AgentContextManager(_policy(context_window=100_000), CharacterTokenEstimator())
    tool = ToolDefinition(
        "large_schema",
        "x" * 1_000,
        {"type": "object", "description": "y" * 1_000},
    )
    context = manager.build(session, run)

    assert estimate_model_context(context, (tool,), manager.estimator) > estimate_model_context(
        context, (), manager.estimator
    )


def test_pressure_eligibility_depends_only_on_stale_boundary(
    tmp_path: Path,
) -> None:
    session, run = _session_run(tmp_path)
    _messages(session).extend(_tool_round("one", "same", "read_file", "tiny"))
    _messages(session).extend(
        _tool_round("two", "same", "read_file", "failed", is_error=True)
    )
    _messages(session).extend(_tool_round(run.run_id, "edit", "edit_file", "edited"))
    _messages(session).append(
        ModelMessage("user", ({"type": "text", "text": "z" * 6_000},), run.run_id)
    )
    manager = AgentContextManager(
        _policy(
            context_window=12_000,
            trigger=0.55,
            target=0.25,
            recent_messages=1,
        ),
        CharacterTokenEstimator(),
    )

    context = _apply_pressure(manager, session, run)
    stale = [
        (sequence, message.content[0]["content"])
        for sequence, message in enumerate(context.messages)
        if message.role == "user"
        and message.content[0].get("type") == "tool_result"
        and "stale tool result masked" in message.content[0]["content"]
    ]

    assert [sequence for sequence, _content in stale] == [1, 3, 5]
    assert "status=failure" in stale[1][1]


def test_pressure_masks_every_stale_block_in_multi_result_message(
    tmp_path: Path,
) -> None:
    session, run = _session_run(tmp_path)
    _messages(session).extend(
        [
            ModelMessage(
                "assistant",
                (
                    {"type": "tool_use", "id": "read", "name": "read_file", "input": {}},
                    {"type": "tool_use", "id": "edit", "name": "edit_file", "input": {}},
                ),
                run.run_id,
            ),
            ModelMessage(
                "user",
                (
                    {
                        "type": "tool_result",
                        "tool_use_id": "read",
                        "content": "read result",
                        "is_error": False,
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "edit",
                        "content": "edit result",
                        "is_error": False,
                    },
                ),
                run.run_id,
            ),
            ModelMessage("user", ({"type": "text", "text": "z" * 6_000},), run.run_id),
        ]
    )
    manager = AgentContextManager(
        _policy(
            context_window=12_000,
            trigger=0.55,
            target=0.25,
            recent_messages=1,
        ),
        CharacterTokenEstimator(),
    )

    context = _apply_pressure(manager, session, run)
    blocks = context.messages[1].content

    assert "stale tool result masked" in blocks[0]["content"]
    assert "stale tool result masked" in blocks[1]["content"]
    assert [block["tool_use_id"] for block in blocks] == [
        block["id"] for block in context.messages[0].content
    ]


def test_ingress_projection_is_replaced_when_result_becomes_stale_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KEYLINE_HOME", str(tmp_path / "keyline-agent-home"))
    session, run = _session_run(tmp_path)
    _messages(session).extend(_tool_round(run.run_id, "read", "read_file", "x" * 4_000))
    _messages(session).append(
        ModelMessage("user", ({"type": "text", "text": "y" * 5_000},), run.run_id)
    )
    manager = AgentContextManager(
        _policy(
            context_window=8_000,
            trigger=0.6,
            target=0.4,
            recent_messages=1,
            ingress_tokens=1_000,
        ),
        CharacterTokenEstimator(),
    )

    context = _apply_pressure(manager, session, run)
    assert "stale tool result masked" in context.messages[1].content[0]["content"]


def test_pressure_exhaustion_only_fails_at_hard_limit(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    _messages(session).append(
        ModelMessage("user", ({"type": "text", "text": "x" * 4_000},), run.run_id)
    )
    estimator = CharacterTokenEstimator()
    above_target = AgentContextManager(
        _policy(context_window=10_000, trigger=0.5, target=0.3),
        estimator,
    )

    context = _apply_pressure(above_target, session, run)

    assert estimate_model_context(context, (), estimator) < 10_000

    hard_limit = AgentContextManager(
        _policy(context_window=4_000, trigger=0.5, target=0.3),
        estimator,
    )
    with pytest.raises(ContextPressureError):
        _apply_pressure(hard_limit, session, run)


@run_async
async def test_loop_does_not_call_model_above_hard_context_limit(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    store = fresh_store(tmp_path, session)
    model = ScriptedModel([])
    manager = AgentContextManager(
        _policy(context_window=500, trigger=0.5, target=0.3),
        CharacterTokenEstimator(),
    )

    with pytest.raises(ContextPressureError):
        await start_run(
            session,
            run,
            model,
            ToolRegistry(),
            context_manager=manager,
            store=store,
            agent_spec=TEST_AGENT_SPEC,
        )
    assert model.contexts == []


@run_async
async def test_loop_externalizes_large_result_but_persists_complete_result(
    tmp_path: Path, monkeypatch
) -> None:
    original = "BEGIN\n" + "value\n" * 400 + "END"
    definition = ToolDefinition("large_read", "read", {"type": "object"})
    registry = ToolRegistry()
    registry.register(
        ToolBinding(definition, lambda _workspace, _arguments: ToolResult(True, original))
    )
    model = ScriptedModel(
        [
            ModelTurn(
                content=(
                    {
                        "type": "tool_use",
                        "id": "large",
                        "name": "large_read",
                        "input": {},
                    },
                ),
                tool_calls=(ToolCall("large", "large_read", {}),),
                stop_reason="tool_use",
            ),
            ModelTurn(
                content=({"type": "text", "text": "done"},),
                stop_reason="end_turn",
            ),
        ]
    )
    session, run = _session_run(tmp_path)
    store = SQLiteStateStore(tmp_path / "keyline.db")
    store.create_session(session)
    home = tmp_path / "keyline-agent-home"
    monkeypatch.setenv("KEYLINE_HOME", str(home))
    manager = AgentContextManager(
        _policy(recent_messages=8, ingress_tokens=600), CharacterTokenEstimator()
    )

    await start_run(
        session,
        run,
        model,
        registry,
        store=store,
        context_manager=manager,
        agent_spec=replace(
            TEST_AGENT_SPEC,
            allowed_tools=TEST_AGENT_SPEC.allowed_tools | {"large_read"},
        ),
    )

    visible = model.contexts[1].messages[-1].content[0]["content"]
    loaded_session = store.load_session(session.session_id)
    persisted = history(store, loaded_session)[-2].content[0]["content"]
    assert "tool result externalized" in visible
    assert len(visible) <= 600
    assert "lines=407" in visible
    assert json.loads(persisted)["stdout"] == original
    output_reference = visible.split("path=", 1)[1].split("]", 1)[0]
    assert output_reference.startswith("@keyline/artifacts/")
    recovered = read_file(
        session.workspace,
        {"path": output_reference, "start_character": 1, "end_character": 10_000},
    )
    assert recovered.ok
    assert "[tool result]\nok: true\nexit_code: None\n[stdout]\n" in recovered.stdout
    assert original in recovered.stdout
    assert recovered.stdout.endswith("\n[stderr]\n")


def test_new_manager_rebuilds_masking_state_from_raw_sqlite_history(
    tmp_path: Path,
) -> None:
    session, run = _session_run(tmp_path)
    store = SQLiteStateStore(tmp_path / "keyline.db")
    store.create_session(session)
    manager = AgentContextManager(
        _policy(
            context_window=12_000,
            trigger=0.55,
            target=0.25,
            recent_messages=1,
        ),
        CharacterTokenEstimator(),
    )
    _messages(session).extend(_tool_round(run.run_id, "shell", "run_shell", "raw-output"))
    ingest(manager, session, _messages(session))
    _messages(session).append(
        ModelMessage("user", ({"type": "text", "text": "z" * 6_000},), run.run_id),
    )
    ingest(manager, session, _messages(session)[2:], start=2)
    store.create_run(session, run, tuple(_messages(session)))

    pressure = manager.measure_pressure(session, run, ())
    assert pressure >= manager.policy.pressure_trigger_tokens
    manager.prepare(session, run, (), instructions="")
    store.checkpoint_run(session, run)

    loaded_session = store.load_session(session.session_id)
    loaded_run = store.load_run(run.run_id)
    restored = AgentContextManager(manager.policy, manager.estimator)
    restored.ingest_messages(
        loaded_session.context_scope, store.read_messages(loaded_run.context_scope_id)
    )
    restored_pressure = restored.measure_pressure(loaded_session, loaded_run, ())
    assert restored_pressure >= restored.policy.pressure_trigger_tokens
    context = restored.prepare(loaded_session, loaded_run, (), instructions="")
    assert "stale tool result masked" in context.messages[1].content[0]["content"]
    assert history(store, loaded_session)[1].content[0]["content"] == "raw-output"


@run_async
async def test_masked_multi_tool_round_survives_process_recovery(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    store = fresh_store(tmp_path, session)
    registry = ToolRegistry()
    output = "recorded evidence " * 140
    registry.register(ToolBinding(
        ToolDefinition("probe", "Collect evidence", {"type": "object"}),
        lambda _, arguments: ToolResult(
            ok=arguments["ok"], stdout=output if arguments["ok"] else "",
            stderr="" if arguments["ok"] else output,
        ),
    ))
    spec = replace(TEST_AGENT_SPEC, allowed_tools=frozenset({"probe", "wait_for_text"}))
    policy = _policy(context_window=6_000, target=0.35, recent_messages=0)
    manager = AgentContextManager(policy, CharacterTokenEstimator())
    first = ScriptedModel([
        ModelTurn(
            (
                {"type": "tool_use", "id": "ok", "name": "probe", "input": {"ok": True}},
                {"type": "tool_use", "id": "error", "name": "probe", "input": {"ok": False}},
            ),
            (ToolCall("ok", "probe", {"ok": True}), ToolCall("error", "probe", {"ok": False})),
            "tool_use",
        ),
        ModelTurn(
            ({"type": "tool_use", "id": "ask", "name": "wait_for_text",
              "input": {"prompt": "Continue?"}},),
            (ToolCall("ask", "wait_for_text", {"prompt": "Continue?"}),),
            "tool_use",
        ),
    ])
    await start_run(
        session, run, first, registry, store=store, agent_spec=spec, context_manager=manager,
    )
    assert run.status is RunStatus.WAITING
    assert store.load_context_checkpoint(run.context_scope_id) is not None
    original = tuple(store.read_messages(run.context_scope_id))

    reopened = SQLiteStateStore(store.database_path)
    restored_session = reopened.load_session(session.session_id)
    restored_run = reopened.load_run(run.run_id)
    receipt = resolve_text_dependency(
        restored_session, restored_run, restored_run.open_dependencies()[0].dependency_id, "yes",
    )
    second = ScriptedModel([
        ModelTurn(({"type": "text", "text": "done"},), stop_reason="end_turn"),
    ])
    await continue_run(
        restored_session, restored_run, second, registry, store=reopened,
        agent_spec=spec, context_manager=AgentContextManager(policy, CharacterTokenEstimator()),
        pending_messages=(receipt,),
    )
    assert restored_run.status is RunStatus.COMPLETED
    call_message, result_message = second.contexts[0].messages[1:3]
    assert [block["id"] for block in call_message.content] == ["ok", "error"]
    assert [block["tool_use_id"] for block in result_message.content] == ["ok", "error"]
    assert [block["is_error"] for block in result_message.content] == [False, True]
    assert call_message.run_id == result_message.run_id == run.run_id
    assert all("stale tool result masked" in block["content"] for block in result_message.content)
    saved = tuple(reopened.read_messages(run.context_scope_id, 0, len(original)))
    assert saved == original
    assert all(output in block["content"] for block in saved[2].message.content)
