from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from keyline_agent.artifacts import open_text_artifact
from keyline_agent.config import DeepSeekConfig
from keyline_agent.context import (
    ContextBudgetPolicy,
    ContextCheckpoint,
    ContextPressureError,
    estimate_model_context,
)
from keyline_agent.context.manager import AgentContextManager
from keyline_agent.models.base import ToolDefinition
from keyline_agent.models.protocol import ModelMessage, ModelTurn, ToolCall
from keyline_agent.models.scripted import ScriptedModel
from keyline_agent.runtime.loop import start_run
from keyline_agent.runtime.state import Run, Session, ToolResult
from keyline_agent.storage.sqlite import SQLiteStateStore
from keyline_agent.tools.files import read_file
from keyline_agent.tools.registry import ToolBinding, ToolRegistry
from tests.history_support import TEST_AGENT_SPEC, fresh_store, history, ingest, run_async


class CharacterTokenEstimator:
    def estimate_text(self, text: str) -> int:
        return len(text)


def test_default_context_budget_reserves_the_full_model_output_limit() -> None:
    assert ContextBudgetPolicy().reserved_output_tokens == DeepSeekConfig().max_tokens == 16_384


def _session_run(tmp_path: Path) -> tuple[Session, Run]:
    session = Session(workspace=tmp_path)
    run = Run(session_id=session.session_id, agent_spec_id="test")
    return session, run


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
    messages: list[ModelMessage] = []
    successful = "HEAD-success-" + "x" * 1_000 + "-TAIL-success"
    failed = "HEAD-failed-" + "y" * 1_000 + "-TAIL-failed"
    messages.extend(_tool_round(run.run_id, "read", "read_file", successful))
    messages.extend(
        _tool_round(run.run_id, "shell", "run_shell", failed, is_error=True)
    )
    estimator = CharacterTokenEstimator()
    manager = AgentContextManager(
        ContextBudgetPolicy(max_tool_result_tokens=600),
        estimator,
    )

    ingest(manager, session, messages)
    context = manager.build(session, run)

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
    assert messages[1].content[0]["content"] == successful
    assert messages[3].content[0]["content"] == failed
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


def test_tool_schemas_contribute_to_pressure(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    manager = AgentContextManager(ContextBudgetPolicy(), CharacterTokenEstimator())
    tool = ToolDefinition(
        "large_schema",
        "x" * 1_000,
        {"type": "object", "description": "y" * 1_000},
    )
    context = manager.build(session, run)

    assert estimate_model_context(context, (tool,), manager.estimator) > estimate_model_context(
        context, (), manager.estimator
    )


@run_async
async def test_tool_results_outside_recent_budget_stay_visible_until_compaction(
    tmp_path: Path,
) -> None:
    session, run = _session_run(tmp_path)
    manager = AgentContextManager(ContextBudgetPolicy(protected_recent_tokens=50))
    round_messages = _tool_round(run.run_id, "read", "read_file", "Original evidence")
    ingest(manager, session, round_messages)
    before = manager.build(session, run)
    new_message = ModelMessage("user", ({"type": "text", "text": "New question"},), run.run_id)
    ingest(manager, session, (new_message,), start=2)

    model = ScriptedModel([])
    context = await manager.prepare(session, run, (), model=model, instructions="")
    assert model.contexts == []
    assert context.messages == (*before.messages, new_message)
    assert context.messages[1].content[0]["content"] == "Original evidence"


@run_async
async def test_loop_does_not_call_model_above_hard_context_limit(tmp_path: Path) -> None:
    session, run = _session_run(tmp_path)
    store = fresh_store(tmp_path, session)
    model = ScriptedModel([])
    manager = AgentContextManager(
        ContextBudgetPolicy(context_window_tokens=500, reserved_output_tokens=0),
        CharacterTokenEstimator(),
    )

    with pytest.raises(ContextPressureError):
        await start_run(
            session,
            run,
            model,
            ToolRegistry(),
            request="Keep working",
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
    store.create_session(session, initial_checkpoint=ContextCheckpoint(max_tool_result_tokens=600))
    home = tmp_path / "keyline-agent-home"
    monkeypatch.setenv("KEYLINE_HOME", str(home))
    manager = AgentContextManager(
        ContextBudgetPolicy(max_tool_result_tokens=600), CharacterTokenEstimator()
    )

    await start_run(
        session,
        run,
        model,
        registry,
        request="Keep working",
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
