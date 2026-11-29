import shutil
import sys
from pathlib import Path

from keyline_agent.models.protocol import ModelTurn, ToolCall
from keyline_agent.models.scripted import ScriptedModel
from keyline_agent.runtime.loop import start_run
from keyline_agent.runtime.state import PlanStatus, PlanStep, Run, RunStatus, Session
from keyline_agent.tools import create_default_registry
from tests.history_support import TEST_AGENT_SPEC, fresh_store, run_async


def _tool_turn(call: ToolCall) -> ModelTurn:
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
async def test_scripted_model_completes_repository_edit(tmp_path: Path) -> None:
    fixture = Path(__file__).resolve().parents[2] / "examples" / "minimal_task"
    workspace = tmp_path / "workspace"
    shutil.copytree(fixture, workspace)
    steps = [
        {"text": "Edit", "status": "in_progress"},
        {"text": "Test", "status": "pending"},
    ]
    model = ScriptedModel(
        [
            _tool_turn(
                ToolCall(
                    "list",
                    "list_files",
                    {"pattern": "*.py"},
                )
            ),
            _tool_turn(ToolCall("read", "read_file", {"path": "calculator.py"})),
            _tool_turn(
                ToolCall(
                    "search",
                    "search_files",
                    {"query": "NotImplementedError", "path": "."},
                )
            ),
            _tool_turn(
                ToolCall("plan", "update_plan", {"steps": steps})
            ),
            _tool_turn(
                ToolCall(
                    "edit",
                    "edit_file",
                    {
                        "path": "calculator.py",
                        "old_text": "    raise NotImplementedError",
                        "new_text": "    return left + right",
                    },
                )
            ),
            _tool_turn(
                ToolCall(
                    "test",
                    "run_tests",
                    {"argv": [sys.executable, "-m", "pytest", "-q"]},
                )
            ),
            ModelTurn(
                content=({"type": "text", "text": "Implemented and tested add."},),
                stop_reason="end_turn",
            ),
        ]
    )
    approvals: list[tuple[Path, tuple[str, ...]]] = []

    def approve(cwd: Path, argv: tuple[str, ...]) -> bool:
        approvals.append((cwd, argv))
        return True

    session = Session(workspace=workspace)
    run = Run(session_id=session.session_id, agent_spec_id="test")
    store = fresh_store(tmp_path, session)
    await start_run(
        session,
        run,
        model,
        create_default_registry(approve),
        request="Implement add",
        store=store,
        agent_spec=TEST_AGENT_SPEC,
    )

    assert run.status is RunStatus.COMPLETED
    assert "return left + right" in (workspace / "calculator.py").read_text()
    assert run.tool_runs[-1].result is not None
    assert run.tool_runs[-1].result.ok
    assert len(approvals) == 1
    assert [tool_run.tool_name for tool_run in run.tool_runs] == [
        "list_files",
        "read_file",
        "search_files",
        "edit_file",
        "run_tests",
    ]
    before, after = model.contexts[3:5]
    assert after.system_prompt == before.system_prompt
    assert model.tool_sets[3] == model.tool_sets[4]
    assert [message.as_dict() for message in after.messages[:len(before.messages)]] == [
        message.as_dict() for message in before.messages
    ]
    call, result = after.messages[len(before.messages):]
    assert call.content[0]["input"] == {"steps": steps}
    assert result.content[0]["tool_use_id"] == call.content[0]["id"]
    assert result.content[0]["is_error"] is False
    assert run.plan == store.load_run(run.run_id).plan == [
        PlanStep("Edit", PlanStatus.IN_PROGRESS), PlanStep("Test", PlanStatus.PENDING),
    ]
