import json
import sqlite3
from pathlib import Path

import pytest

from keyline_agent.context import ContextCheckpoint
from keyline_agent.context.budget import ContextTokenMeasurement
from keyline_agent.context.state import ContextCompaction, Handoff
from keyline_agent.models.protocol import ModelMessage
from keyline_agent.runtime.persistence import RunStore
from keyline_agent.runtime.state import (
    Dependency,
    PlanStatus,
    PlanStep,
    Run,
    RunStatus,
    Session,
)
from keyline_agent.storage.errors import RunNotFoundError, StorageError
from keyline_agent.storage.sqlite import SQLiteStateStore


def _waiting_run(session: Session) -> tuple[Run, list[ModelMessage]]:
    run = Run(
        session_id=session.session_id,
        model_name="deepseek-v4-flash",
        max_steps=7,
        model_turns=2,
        agent_spec_id="test",
    )
    run.transition(RunStatus.RUNNING)
    messages = [
            ModelMessage(
                role="user",
                content=({"type": "text", "text": "选择发布颜色"},),
                run_id=run.run_id,
            ),
            ModelMessage(
                role="assistant",
                content=(
                    {"type": "thinking", "thinking": "需要用户决定"},
                    {
                        "type": "tool_use",
                        "id": "ask-1",
                        "name": "wait_for_text",
                        "input": {"prompt": "发布按钮使用什么颜色？"},
                    },
                ),
                run_id=run.run_id,
            ),
            ModelMessage(
                role="user",
                content=(
                    {
                        "type": "tool_result",
                        "tool_use_id": "ask-1",
                        "content": "dependency registered",
                        "is_error": False,
                    },
                ),
                run_id=run.run_id,
            ),
        ]
    run.add_dependency(
        Dependency(
            tool_call_id="ask-1",
            prompt="发布按钮使用什么颜色？",
        ),
    )
    run.transition(RunStatus.WAITING)
    return run, messages


def test_schema_initialization_and_session_run_round_trip(tmp_path: Path) -> None:
    database = tmp_path / "state" / "keyline.db"
    store: RunStore = SQLiteStateStore(database)
    session = Session(workspace=tmp_path)
    store.create_session(session)
    run, messages = _waiting_run(session)
    store.create_run(session, run, tuple(messages))

    reopened: RunStore = SQLiteStateStore(database)
    loaded_session = reopened.load_session(session.session_id)
    loaded_run = reopened.load_run(run.run_id)

    assert store.initial_request(loaded_run.run_id) == "选择发布颜色"
    assert loaded_run.status is RunStatus.WAITING
    assert loaded_run.model_turns == 2
    assert loaded_run.max_steps == 7
    loaded_messages = tuple(store.read_messages(run.context_scope_id))
    assert loaded_messages[1].message.content[0]["thinking"] == "需要用户决定"
    assert loaded_messages[1].message.run_id == run.run_id
    assert loaded_run.dependencies[0].tool_call_id == "ask-1"
    assert loaded_run.session_id == session.session_id
    assert not hasattr(loaded_session, "messages")
    with sqlite3.connect(database) as connection:
        session_columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(sessions)")
        }
        run_columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(runs)")
        }
        dependency_columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(dependencies)")
        }
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    assert "response_text" not in dependency_columns
    assert "version" not in session_columns
    assert "version" not in run_columns
    assert not hasattr(loaded_session, "version")
    assert not hasattr(loaded_run, "version")
    assert "dependencies" in tables
    assert "work_items" not in tables
    assert "work_id" not in dependency_columns
    assert "wait_conditions" not in tables

    with pytest.raises(RunNotFoundError):
        store.load_run("missing")


def test_messages_are_append_only_and_support_range_queries(tmp_path: Path) -> None:
    database = tmp_path / "keyline.db"
    store = SQLiteStateStore(database)
    session = Session(workspace=tmp_path)
    store.create_session(session)
    run, messages = _waiting_run(session)
    first = tuple(messages[:2])
    first_appended = store.create_run(session, run, first[:1])
    first_appended += store.checkpoint_run(session, run, first[1:])
    with sqlite3.connect(database) as connection:
        original_rows = connection.execute(
            "SELECT sequence, content_json FROM messages ORDER BY sequence"
        ).fetchall()

    second_appended = store.checkpoint_run(session, run, (messages[2],))

    assert [item.sequence for item in first_appended] == [0, 1]
    assert [item.message for item in first_appended] == list(first)
    assert [item.sequence for item in second_appended] == [2]
    assert second_appended[0].message == messages[2]
    assert store.message_count(run.context_scope_id) == 3
    assert store.has_run_messages(run.run_id)
    assert not store.has_run_messages("missing-run")
    ranged = tuple(store.read_messages(run.context_scope_id, 1, 3))
    assert [item.sequence for item in ranged] == [1, 2]
    assert [item.message for item in ranged] == messages[1:]
    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT sequence, content_json FROM messages WHERE sequence < 2 ORDER BY sequence"
        ).fetchall() == original_rows


def test_context_checkpoint_is_small_separate_metadata_with_revision_cas(
    tmp_path: Path,
) -> None:
    database = tmp_path / "keyline.db"
    store = SQLiteStateStore(database)
    session = Session(workspace=tmp_path)
    store.create_session(session)
    run, messages = _waiting_run(session)
    store.create_run(session, run, tuple(messages))
    checkpoint = ContextCheckpoint(
        source_message_count=3,
        token_measurement=ContextTokenMeasurement(900, 2, "0" * 64, 40),
    )

    saved = store.save_context_checkpoint(run.context_scope_id, checkpoint)

    assert saved.revision == 1
    assert store.load_context_checkpoint(run.context_scope_id) == saved
    with sqlite3.connect(database) as connection:
        snapshot = connection.execute(
            "SELECT snapshot_json FROM context_checkpoints WHERE scope_id = ?",
            (run.context_scope_id,),
        ).fetchone()[0]
    assert "需要用户决定" not in snapshot
    assert set(json.loads(snapshot)) == {
        "source_message_count", "compaction", "max_tool_result_tokens", "token_measurement",
        "memory_snapshot", "format_version",
    }
    with pytest.raises(StorageError, match="revision is stale"):
        store.save_context_checkpoint(run.context_scope_id, checkpoint)

    store.checkpoint_run(
        session,
        run,
        (ModelMessage("user", ({"type": "text", "text": "suffix"},), run.run_id),),
    )
    with pytest.raises(StorageError, match="current transcript tail"):
        store.save_context_checkpoint(run.context_scope_id, saved)

    payload = json.loads(snapshot)
    payload["token_measurement"]["tokens"] = -1
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE context_checkpoints SET snapshot_json = ? WHERE scope_id = ?",
            (json.dumps(payload), run.context_scope_id),
        )
    with pytest.raises(StorageError, match="checkpoint fields are invalid"):
        store.load_context_checkpoint(run.context_scope_id)


@pytest.mark.parametrize(
    "missing", ["compaction", "memory_snapshot", "format_version", "plan_snapshot", "plan_run_id"],
)
def test_incomplete_checkpoint_is_rejected_without_changing_transcript(
    tmp_path: Path, missing: str,
) -> None:
    store = SQLiteStateStore(tmp_path / "keyline.db")
    session = Session(workspace=tmp_path)
    store.create_session(session)
    run, messages = _waiting_run(session)
    transcript = store.create_run(session, run, tuple(messages))
    store.save_context_checkpoint(
        run.context_scope_id,
        ContextCheckpoint(
            source_message_count=len(transcript),
            compaction=ContextCompaction(
                "Historical record", Handoff("Choose a color", "", "Waiting", "", "", "", "", ""),
                1, len(transcript),
            ),
        ),
    )
    with sqlite3.connect(store.database_path) as connection:
        snapshot = connection.execute("SELECT snapshot_json FROM context_checkpoints").fetchone()[0]
        incomplete = json.loads(snapshot)
        target = incomplete["compaction"] if missing.startswith("plan_") else incomplete
        del target[missing]
        connection.execute(
            "UPDATE context_checkpoints SET snapshot_json = ?", (json.dumps(incomplete),),
        )

    with pytest.raises(StorageError, match="checkpoint fields are invalid"):
        store.load_context_checkpoint(run.context_scope_id)
    assert tuple(store.read_messages(run.context_scope_id)) == transcript

@pytest.mark.parametrize("old_version", [0, 15, 16, 17])
def test_incompatible_development_schema_is_rejected(
    tmp_path: Path, old_version: int
) -> None:
    database = tmp_path / "keyline.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE existing_data (value TEXT)")
        connection.execute("INSERT INTO existing_data VALUES ('keep existing state')")
        connection.execute(f"PRAGMA user_version = {old_version}")
    original = database.read_bytes()

    with pytest.raises(StorageError, match="incompatible with current development schema"):
        SQLiteStateStore(database)

    assert database.read_bytes() == original


def test_environment_api_key_is_not_written_to_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "canary-key-that-must-not-be-persisted"
    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    database = tmp_path / "keyline.db"
    store = SQLiteStateStore(database)
    session = Session(workspace=tmp_path)
    store.create_session(session)
    run, messages = _waiting_run(session)
    store.create_run(session, run, tuple(messages))

    assert secret.encode() not in database.read_bytes()


def test_checkpoint_failure_rolls_back_the_complete_snapshot(tmp_path: Path) -> None:
    store = SQLiteStateStore(tmp_path / "keyline.db")
    session = Session(workspace=tmp_path)
    store.create_session(session)
    run, messages = _waiting_run(session)
    store.create_run(session, run, tuple(messages))

    loaded_session = store.load_session(session.session_id)
    loaded_run = store.load_run(run.run_id)
    original_messages = tuple(store.read_messages(run.context_scope_id))
    loaded_run.plan = [PlanStep("must roll back", PlanStatus.PENDING)]
    pending = (
        ModelMessage(
            role="user",
            content=({"type": "text", "text": "invalid foreign key"},),
            run_id="missing-run",
        ),
    )
    with pytest.raises(StorageError, match="Run messages must originate from"):
        store.checkpoint_run(loaded_session, loaded_run, pending)

    assert tuple(store.read_messages(run.context_scope_id)) == original_messages
    assert store.load_run(run.run_id).plan == []


def test_run_agent_cannot_change_after_creation(tmp_path: Path) -> None:
    store = SQLiteStateStore(tmp_path / "keyline.db")
    session = Session(workspace=tmp_path)
    store.create_session(session)
    run, messages = _waiting_run(session)
    store.create_run(session, run, tuple(messages))
    loaded_session = store.load_session(session.session_id)
    loaded_run = store.load_run(run.run_id)
    loaded_run.agent_spec_id = "different"

    with pytest.raises(StorageError, match="invalid session membership"):
        store.checkpoint_run(loaded_session, loaded_run)

    assert store.load_run(run.run_id).agent_spec_id == "test"
