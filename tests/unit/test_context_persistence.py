from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from keyline_agent.artifacts import open_text_artifact
from keyline_agent.context import (
    ContextBudgetPolicy,
    ContextCheckpoint,
    ContextStateError,
)
from keyline_agent.context.manager import AgentContextManager
from keyline_agent.context.state import ContextCompaction, Handoff, TextRetention
from keyline_agent.models.protocol import ModelMessage
from keyline_agent.runtime.state import Run, Session
from keyline_agent.storage.sqlite import SQLiteStateStore
from tests.history_support import fresh_store, history


class Characters:
    def estimate_text(self, text: str) -> int:
        return len(text)


def _messages(run: Run, count: int) -> tuple[ModelMessage, ...]:
    return tuple(
        ModelMessage(
            "user",
            ({"type": "text", "text": f"message {index}"},),
            run.run_id,
        )
        for index in range(count)
    )


def test_restore_streams_the_transcript_and_appended_suffix(
    tmp_path: Path,
) -> None:
    session = Session(workspace=tmp_path)
    run = Run(session_id=session.session_id, agent_spec_id="test")
    store = fresh_store(tmp_path, session)
    store.create_run(session, run, _messages(run, 6))
    checkpoint = ContextCheckpoint(source_message_count=6)
    saved = store.save_context_checkpoint(run.context_scope_id, checkpoint)
    store.checkpoint_run(
        session,
        run,
        (ModelMessage("user", ({"type": "text", "text": "new suffix"},), run.run_id),),
    )
    reads: list[tuple[int, int | None]] = []

    def read(start: int, end: int | None):
        reads.append((start, end))
        yield from store.read_messages(run.context_scope_id, start, end)

    manager = AgentContextManager(estimator=Characters())
    manager.restore(session.context_scope, saved, store.message_count(run.context_scope_id), read)

    context = manager.build(session, run)
    assert reads == [(0, 7)]
    assert context.messages == tuple(history(store, session))
    assert manager.message_count(session.context_scope) == 7
    assert manager.pending_checkpoint(session.context_scope) is None


def test_restore_rebuilds_externalized_result_and_reuses_its_path(tmp_path: Path) -> None:
    session = Session(workspace=tmp_path)
    run = Run(session_id=session.session_id, agent_spec_id="test")
    policy = ContextBudgetPolicy(max_tool_result_tokens=600)
    store = SQLiteStateStore(tmp_path / "state.db")
    store.create_session(session, initial_checkpoint=ContextCheckpoint(max_tool_result_tokens=600))
    original = "line\n" * 1_000
    messages = (
        ModelMessage("user", ({"type": "text", "text": "Run the tool"},), run.run_id),
        ModelMessage(
            "assistant",
            ({"type": "tool_use", "id": "large", "name": "test", "input": {}},),
            run.run_id,
        ),
        ModelMessage(
            "user",
            (
                {
                    "type": "tool_result",
                    "tool_use_id": "large",
                    "content": original,
                    "is_error": False,
                },
            ),
            run.run_id,
        ),
    )
    appended = store.create_run(session, run, messages)
    manager = AgentContextManager(policy, Characters())
    manager.ingest_messages(session.context_scope, appended)
    before = manager.build(session, run)

    restored = AgentContextManager(replace(policy, max_tool_result_tokens=10_000), Characters())
    checkpoint = SQLiteStateStore(store.database_path).load_context_checkpoint(run.context_scope_id)
    assert checkpoint is not None and checkpoint.source_message_count == 0
    restored.restore(
        session.context_scope,
        checkpoint,
        store.message_count(run.context_scope_id),
        lambda start, end: store.read_messages(run.context_scope_id, start, end),
    )

    assert restored.build(session, run) == before
    marker = before.messages[2].content[0]["content"]
    reference = marker.split("path=", 1)[1].split("]", 1)[0]
    assert reference.startswith("@keyline/artifacts/")
    stream = open_text_artifact(reference)
    assert stream is not None
    with stream:
        assert stream.read() == original
    assert history(store, session)[2].content[0]["content"] == original


@pytest.mark.parametrize(
    "checkpoint",
    (
        ContextCheckpoint(source_message_count=4),
        ContextCheckpoint(
            source_message_count=3,
            compaction=ContextCompaction(
                "memory", Handoff("objective", "", "state", "", "", "", "", ""), 0, 4,
            ),
        ),
        ContextCheckpoint(
            source_message_count=3,
            compaction=ContextCompaction(
                "memory", Handoff("objective", "", "state", "", "", "", "", ""), 1, 3,
                TextRetention(10, 10),
            ),
        ),
    ),
)
def test_restore_rejects_incompatible_or_invalid_metadata(
    tmp_path: Path, checkpoint: ContextCheckpoint
) -> None:
    session = Session(workspace=tmp_path)
    run = Run(session_id=session.session_id, agent_spec_id="test")
    store = fresh_store(tmp_path, session)
    store.create_run(session, run, _messages(run, 3))
    manager = AgentContextManager(estimator=Characters())

    with pytest.raises(ContextStateError):
        manager.restore(
            session.context_scope,
            replace(checkpoint, revision=1),
            store.message_count(run.context_scope_id),
            lambda start, end: store.read_messages(run.context_scope_id, start, end),
        )


@pytest.mark.parametrize("pending_tool", [True, False], ids=["pending-call", "orphan-result"])
def test_restore_checks_tool_round_after_saved_handoff(tmp_path: Path, pending_tool: bool) -> None:
    session = Session(workspace=tmp_path)
    run = Run(session_id=session.session_id, agent_spec_id="test")
    store = fresh_store(tmp_path, session)
    call = ModelMessage(
        "assistant", ({"type": "tool_use", "id": "read", "name": "read", "input": {}},),
        run.run_id,
    )
    messages = (*_messages(run, 1), call)
    anchor = 1
    if not pending_tool:
        messages = (*messages, ModelMessage(
            "user", ({"type": "tool_result", "tool_use_id": "read", "content": "data"},),
            run.run_id,
        ))
        anchor = 2
    transcript = store.create_run(session, run, messages)
    saved = store.save_context_checkpoint(
        run.context_scope_id,
        ContextCheckpoint(
            source_message_count=len(transcript),
            compaction=ContextCompaction(
                "memory", Handoff("objective", "", "state", "", "", "", "", ""), anchor, anchor,
            ),
        ),
    )
    manager = AgentContextManager()
    def restore() -> None:
        manager.restore(
            session.context_scope, saved, len(transcript),
            lambda start, end: store.read_messages(run.context_scope_id, start, end),
        )

    if pending_tool:
        restore()
        assert manager.build(session, run).messages[-1] == call
        assert manager.message_count(session.context_scope) == len(transcript)
    else:
        with pytest.raises(ContextStateError, match="Invalid compacted history"):
            restore()
        assert not manager.is_initialized(session.context_scope)
    assert tuple(store.read_messages(run.context_scope_id)) == transcript
