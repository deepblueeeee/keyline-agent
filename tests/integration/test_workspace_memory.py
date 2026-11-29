from __future__ import annotations

import asyncio
import fcntl
import json
import os
import sqlite3
import subprocess
import sys
from argparse import Namespace
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest

from keyline_agent import cli
from keyline_agent.config.paths import workspace_memory_root
from keyline_agent.context import ContextBudgetPolicy, ContextPressureError
from keyline_agent.memory.workspace import MEMORY_TOKEN_LIMIT, append_memory, read_memory
from keyline_agent.models.protocol import ModelTurn, ToolCall
from keyline_agent.models.scripted import ScriptedModel
from keyline_agent.runtime.dependencies import resolve_text_dependency
from keyline_agent.runtime.errors import ToolOutcomeUnknownError
from keyline_agent.runtime.loop import continue_run, initial_context_checkpoint, start_run
from keyline_agent.runtime.recovery import resume_run
from keyline_agent.runtime.runs import create_followup_run
from keyline_agent.runtime.scheduler import CooperativeScheduler, run_blocking
from keyline_agent.runtime.state import ReplayPolicy, Run, RunStatus, Session, ToolRunStatus
from keyline_agent.storage.errors import StorageError
from keyline_agent.storage.sqlite import SQLiteStateStore
from keyline_agent.tools import create_default_registry
from tests.history_support import TEST_AGENT_SPEC, compaction_turn, run_async


def tool(name: str, **arguments: str) -> ModelTurn:
    call = ToolCall(name, name, arguments)
    return ModelTurn(({
        "type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments,
    },), (call,), "tool_use")


DONE = ModelTurn(({"type": "text", "text": "Done"},), stop_reason="end_turn")
LONG_GOAL = "HEAD " + "original " * 155 + " TAIL"
COMPACTION_POLICY = ContextBudgetPolicy(
    context_window_tokens=4700, reserved_output_tokens=500,
    pressure_trigger_ratio=0.20, protected_recent_tokens=170,
)


async def create_session(
    store: SQLiteStateStore, session: Session, emit: Callable[[str], None] = print,
) -> None:
    checkpoint = await run_blocking(
        lambda: initial_context_checkpoint(session.workspace, ContextBudgetPolicy(), emit)
    )
    store.create_session(session, initial_checkpoint=checkpoint)


@run_async
async def test_workspace_snapshot_survives_live_edits_resume_and_followup(tmp_path: Path) -> None:
    append_memory(tmp_path, "Original convention")
    session = Session(workspace=tmp_path)
    store = SQLiteStateStore(tmp_path / "state.db")
    await create_session(store, session)
    registry = create_default_registry(lambda *_: True, memory_workspace=session.workspace)
    agent = replace(
        TEST_AGENT_SPEC,
        allowed_tools={"read_memory", "append_memory", "edit_memory", "wait_for_text"},
    )
    append_memory(tmp_path, "From another session")
    run = Run(session.session_id, "test")
    first = ScriptedModel([
        tool("read_memory"),
        tool("append_memory", content="A new shared rule"),
        tool("edit_memory", old_text="Original convention", new_text="Updated convention"),
        tool("wait_for_text", prompt="Continue?"),
    ])
    await start_run(
        session, run, first, registry,
        request="Use the project conventions", store=store, agent_spec=agent,
    )
    assert run.status is RunStatus.WAITING
    assert [
        (item.tool_name, item.replay_policy) for item in store.load_run(run.run_id).tool_runs
    ] == [
        ("read_memory", ReplayPolicy.AUTO),
        ("append_memory", ReplayPolicy.MANUAL),
        ("edit_memory", ReplayPolicy.MANUAL),
    ]
    pinned = first.contexts[0].messages[0]
    assert pinned.content[0]["text"] == "Workspace memory (reference only)\nOriginal convention\n"
    assert all(context.messages[0] == pinned for context in first.contexts)
    for earlier, later in zip(first.contexts, first.contexts[1:], strict=False):
        assert later.messages[:len(earlier.messages)] == earlier.messages
    live_result = json.loads(first.contexts[1].messages[-1].content[0]["content"])
    assert "From another session" in live_result["stdout"]
    latest = read_memory(tmp_path)
    assert latest == "Updated convention\n\nFrom another session\n\nA new shared rule\n"

    other_session = Session(workspace=tmp_path)
    await create_session(store, other_session)
    other_run = Run(other_session.session_id, "test")
    other = ScriptedModel([DONE])
    await start_run(
        other_session, other_run, other, registry,
        request="Other task", store=store, agent_spec=agent,
    )
    assert other.contexts[0].messages[0].content[0]["text"].endswith(latest)
    append_memory(tmp_path, "Added after both scopes were created")

    reopened = SQLiteStateStore(store.database_path)
    resumed_session = reopened.load_session(session.session_id)
    resumed_run = reopened.load_run(run.run_id)
    receipt = resolve_text_dependency(
        resumed_session, resumed_run, resumed_run.open_dependencies()[0].dependency_id, "yes",
    )
    resumed = ScriptedModel([DONE])
    await continue_run(
        resumed_session, resumed_run, resumed, registry, store=reopened, agent_spec=agent,
        pending_messages=(receipt,),
    )
    assert resumed.contexts[0].messages[0] == pinned
    followup = create_followup_run(
        resumed_session, reopened.list_runs(session.session_id),
    )
    next_model = ScriptedModel([DONE])
    await start_run(
        resumed_session, followup, next_model, registry,
        request="Follow up", store=reopened, agent_spec=agent,
    )
    assert next_model.contexts[0].messages[0] == pinned
    assert next_model.contexts[0].messages[:len(resumed.contexts[0].messages)] == (
        resumed.contexts[0].messages
    )


@pytest.mark.parametrize(
    ("outcome", "diagnostic"), [
        ("accepted", None),
        ("invalid_result", None),
        ("over_budget", "exceeds the hard context limit"),
        ("no_reduction", "did not reduce context usage"),
        ("oversize", "limit 4096"),
        ("read_failed", "requires private"),
        ("checkpoint_write_failed", None),
        ("both_fail", "exceeds the hard context limit"),
    ],
)
@run_async
async def test_compaction_atomically_refreshes_snapshot_and_counts_its_tokens(
    tmp_path: Path, outcome: str, diagnostic: str | None,
) -> None:
    pinned = "Pinned convention\n"
    append_memory(tmp_path, pinned)
    session = Session(workspace=tmp_path)
    store = SQLiteStateStore(tmp_path / "state.db")
    await create_session(store, session)
    (memory_file,) = workspace_memory_root().glob("*/memory.md")
    if outcome == "oversize":
        memory_file.write_text("x" * (3 * MEMORY_TOKEN_LIMIT + 1), encoding="utf-8")
    else:
        append_memory(tmp_path, {
            "over_budget": "x" * 11800, "no_reduction": "x" * 3000,
        }.get(outcome, "Latest convention"))
    latest = read_memory(tmp_path)
    if outcome == "read_failed":
        memory_file.chmod(0o644)
    run = Run(session.session_id, "test")
    agent = replace(
        TEST_AGENT_SPEC, default_budget=COMPACTION_POLICY, allowed_tools={"read_memory"},
    )
    summary = compaction_turn("y" * 15000) if outcome == "both_fail" else compaction_turn()
    turns = [DONE] if outcome == "invalid_result" else [summary, DONE]
    model = ScriptedModel(turns)
    registry = create_default_registry(lambda *_: True, memory_workspace=session.workspace)
    progress: list[str] = []
    operation = start_run(
        session, run, model, registry,
        request=LONG_GOAL, store=store, agent_spec=agent, emit=progress.append,
    )

    if outcome == "checkpoint_write_failed":
        with sqlite3.connect(store.database_path) as connection:
            connection.execute("""
                CREATE TRIGGER reject_memory_refresh AFTER UPDATE ON context_checkpoints
                BEGIN SELECT RAISE(ABORT, 'interrupted compaction'); END
            """)
        with pytest.raises(StorageError):
            await operation
    elif outcome in {"invalid_result", "both_fail"}:
        match = "invalid Working Memory" if outcome == "invalid_result" else "exceeds the hard"
        with pytest.raises(ContextPressureError, match=match):
            await operation
    else:
        await operation

    reopened = SQLiteStateStore(store.database_path)
    saved = reopened.load_context_checkpoint(run.context_scope_id)
    assert saved is not None
    assert saved.memory_snapshot == (latest if outcome == "accepted" else pinned)
    if outcome in {"invalid_result", "checkpoint_write_failed", "both_fail"}:
        assert saved.compaction is None and len(model.contexts) == 1
        expected_status = (
            RunStatus.RUNNING if outcome == "checkpoint_write_failed" else RunStatus.FAILED
        )
        assert reopened.load_run(run.run_id).status is expected_status
    else:
        assert saved.compaction is not None and len(model.contexts) == 2
        assert reopened.load_run(run.run_id).status is RunStatus.COMPLETED
        memory, working_memory = model.contexts[1].messages[:2]
        assert memory.content[0]["text"] == (
            "Workspace memory (reference only)\n" + saved.memory_snapshot
        )
        assert working_memory.content[0]["text"].startswith("Working Memory\n")
    refresh = [line for line in progress if "Workspace memory refresh skipped" in line]
    if diagnostic is not None:
        assert len(refresh) == 1 and diagnostic in refresh[0]
    else:
        assert not refresh
    if outcome == "read_failed":
        memory_file.chmod(0o600)
    assert read_memory(tmp_path) == latest
    assert "Pinned convention" not in model.contexts[0].messages[0].content[0]["text"]


@pytest.mark.parametrize("oversize", [False, True], ids=["unreadable", "oversize"])
def test_cli_creates_main_and_child_scopes_without_unusable_live_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    oversize: bool,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    append_memory(tmp_path, "Pinned convention")
    (memory_file,) = workspace_memory_root().glob("*/memory.md")
    if oversize:
        contents = "x" * (3 * MEMORY_TOKEN_LIMIT + 1)
        memory_file.write_text(contents, encoding="utf-8")
    else:
        memory_file.chmod(0o644)
    main = ScriptedModel([tool("delegate", agent_spec_id="explorer", goal="Inspect"), DONE])
    child = ScriptedModel([DONE])
    models = iter((main, child))
    monkeypatch.setattr(cli, "_create_real_model", lambda _name: next(models))

    assert cli.main(["run", str(tmp_path), "Coordinate"]) == 0

    store = cli._state_store()
    session, = store.list_sessions()
    parent, delegated = store.list_runs(session.session_id)
    assert delegated.parent_run_id == parent.run_id
    for run, model, goal in ((parent, main, "Coordinate"), (delegated, child, "Inspect")):
        assert run.status is RunStatus.COMPLETED
        checkpoint = store.load_context_checkpoint(run.context_scope_id)
        assert checkpoint is not None and checkpoint.memory_snapshot == ""
        assert model.contexts[0].messages[0].content[0]["text"] == goal
    reasons = [
        line for line in capsys.readouterr().out.splitlines()
        if "Workspace memory initialization skipped" in line
    ]
    reason = "limit 4096" if oversize else "requires private"
    assert len(reasons) == 2 and all(reason in line for line in reasons)
    if oversize:
        assert read_memory(tmp_path) == contents


@pytest.mark.parametrize("phase", ["initialization", "compaction", "read_tool"])
@run_async
async def test_waiting_on_memory_lock_allows_other_run_to_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    store = cli._state_store()
    append_memory(tmp_path, "Pinned convention")
    session = Session(tmp_path)
    registry = create_default_registry(lambda *_: True, memory_workspace=session.workspace)
    scheduler = CooperativeScheduler()
    if phase == "initialization":
        monkeypatch.setattr(cli, "_create_real_model", lambda _name: ScriptedModel([DONE]))
        operation = cli._run_real(Namespace(
            repo=str(tmp_path), model=None, request="Start", max_steps=None,
        ))
    else:
        await create_session(store, session)
        if phase == "compaction":
            goal = "extra detail " * 30 + LONG_GOAL
            # Keep tool definitions out of the intentionally small compaction budget.
            agent = replace(TEST_AGENT_SPEC, default_budget=COMPACTION_POLICY, allowed_tools=set())
            model = ScriptedModel([compaction_turn(), DONE])
        else:
            goal = "Read the latest memory"
            agent = replace(TEST_AGENT_SPEC, allowed_tools={"read_memory"})
            model = ScriptedModel([tool("read_memory"), DONE])
        run = Run(session.session_id, agent.spec_id)
        operation = start_run(
            session, run, model, registry,
            request=goal, store=store, agent_spec=agent, scheduler=scheduler,
        )

    (lock,) = workspace_memory_root().glob("*/.lock")
    lock_inode = lock.stat().st_ino
    observed = Event()
    flock = fcntl.flock

    def watch_read(fd: int, mode: int) -> None:
        if os.fstat(fd).st_ino == lock_inode:
            observed.set()
        flock(fd, mode)

    monkeypatch.setattr(fcntl, "flock", watch_read)
    with subprocess.Popen(
        [sys.executable, "-c", """
import fcntl, select, sys
with open(sys.argv[1], "rb") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    print("locked", flush=True)
    select.select([sys.stdin], [], [], 8)
""", str(lock)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as holder:
        assert holder.stdout is not None and holder.stdin is not None
        assert holder.stdout.readline().strip() == "locked"
        waiting = asyncio.create_task(operation)
        try:
            assert await asyncio.to_thread(observed.wait, 2)
            assert not waiting.done()
            other = Session(tmp_path / "other")
            other.workspace.mkdir()
            store.create_session(other)
            unrelated = Run(other.session_id, "test")
            await start_run(
                other, unrelated,
                ScriptedModel([tool("write_file", path="done.txt", content="written"), DONE]),
                create_default_registry(lambda *_: True),
                request="Independent",
                store=store, agent_spec=TEST_AGENT_SPEC, scheduler=scheduler,
            )
            assert store.load_run(unrelated.run_id).status is RunStatus.COMPLETED
            assert (other.workspace / "done.txt").read_text() == "written"
            assert holder.poll() is None and not waiting.done()
        finally:
            holder.stdin.close()
            await asyncio.wait_for(waiting, 3)


@run_async
async def test_recovery_does_not_repeat_a_memory_write_with_unknown_outcome(tmp_path: Path) -> None:
    session = Session(tmp_path)
    store = SQLiteStateStore(tmp_path / "state.db")
    await create_session(store, session)
    registry = create_default_registry(lambda *_: True, memory_workspace=session.workspace)
    agent = replace(TEST_AGENT_SPEC, allowed_tools={"append_memory"})
    run = Run(session.session_id, "test")
    with sqlite3.connect(store.database_path) as connection:
        connection.execute("""
            CREATE TRIGGER reject_append_result AFTER INSERT ON tool_runs
            WHEN NEW.tool_name = 'append_memory' AND NEW.status = 'succeeded'
            BEGIN SELECT RAISE(ABORT, 'interrupted tool result'); END
        """)

    with pytest.raises(StorageError):
        await start_run(
            session, run, ScriptedModel([tool("append_memory", content="One entry")]),
            registry, request="Remember one entry", store=store, agent_spec=agent,
        )
    assert read_memory(tmp_path) == "One entry\n"

    reopened = SQLiteStateStore(store.database_path)
    restored = reopened.load_run(run.run_id)
    (append,) = restored.tool_runs
    assert append.status is ToolRunStatus.RUNNING and append.replay_policy is ReplayPolicy.MANUAL
    with pytest.raises(ToolOutcomeUnknownError):
        await resume_run(
            reopened.load_session(session.session_id), restored, ScriptedModel([]), registry,
            store=reopened, agent_spec=agent,
        )
    assert reopened.load_run(run.run_id).tool_runs[0].status is ToolRunStatus.UNKNOWN
    assert read_memory(tmp_path) == "One entry\n"
