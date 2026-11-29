"""Helpers for tests whose context streams are owned by SQLite."""

import asyncio
import json
from collections.abc import Callable, Coroutine
from dataclasses import asdict
from functools import wraps
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

from keyline_agent.context import SequencedMessage
from keyline_agent.context.manager import AgentContextManager
from keyline_agent.context.state import Handoff
from keyline_agent.models.protocol import ModelContext, ModelMessage, ModelTurn
from keyline_agent.runtime.agents import AgentSpec
from keyline_agent.runtime.persistence import RunStore
from keyline_agent.runtime.state import Session
from keyline_agent.storage.sqlite import SQLiteStateStore
from keyline_agent.tools import create_default_registry, runtime_tool_definitions

TEST_AGENT_SPEC = AgentSpec(
    spec_id="test",
    model_name="scripted",
    instructions="Follow the scripted test turns.",
    allowed_tools=frozenset(
        {
            "not_registered",
            *(definition.name for definition in runtime_tool_definitions()),
            *(
                definition.name
                for definition in create_default_registry(
                    lambda _cwd, _argv: True
                ).definitions()
            ),
        }
    ),
)


def compaction_turn(memory: str = "Earlier work", *, state: str = "Ready to continue") -> ModelTurn:
    handoff = Handoff("Finish the task", "", state, "", "", "", "", "")
    result = json.dumps({"working_memory": memory, "handoff": asdict(handoff)})
    return ModelTurn(({"type": "text", "text": result},), stop_reason="end_turn")


def fresh_store(path: Path, session: Session) -> SQLiteStateStore:
    store = SQLiteStateStore(path / f"{session.session_id}.db")
    store.create_session(session)
    return store


def history(store: RunStore, session: Session) -> list[ModelMessage]:
    return [
        item.message
        for item in store.read_messages(session.context_scope.scope_id)
    ]


def initial_prompt(context: ModelContext) -> str:
    return next(
        block["text"]
        for message in context.messages
        if message.role == "user" and message.run_id
        for block in message.content
        if block["type"] == "text"
    )


def working_directory(context: ModelContext) -> Path:
    return Path(json.loads(context.system_prompt.rsplit("\n\nWorkspace\n", 1)[1]))


def ingest(
    manager: AgentContextManager,
    session: Session,
    messages: list[ModelMessage] | tuple[ModelMessage, ...],
    *,
    start: int = 0,
) -> None:
    manager.ingest_messages(
        session.context_scope,
        tuple(
            SequencedMessage(start + index, message)
            for index, message in enumerate(messages)
        ),
    )


_P = ParamSpec("_P")
_R = TypeVar("_R")


def run_async(function: Callable[_P, Coroutine[Any, Any, _R]]) -> Callable[_P, _R]:
    """Run one deterministic async scenario in a fresh event loop."""
    @wraps(function)
    def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        return asyncio.run(function(*args, **kwargs))

    return run
