"""Maintain a flat model-visible message sequence for one ContextScope."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path

from keyline_agent.context.budget import (
    ContextBudgetPolicy,
    TokenEstimator,
    Utf8TokenEstimator,
    compact_json,
    measure_model_context,
    measure_model_turn,
)
from keyline_agent.context.errors import ContextPressureError, ContextStateError
from keyline_agent.context.projection import project_message, stale_marker
from keyline_agent.context.render import render_context
from keyline_agent.context.state import ContextCheckpoint, SequencedMessage
from keyline_agent.models.base import ToolDefinition
from keyline_agent.models.protocol import ModelContext, ModelMessage, ModelTurn, same_tool_round
from keyline_agent.runtime.state import ContextScope, Run, Session


class AgentContextManager:
    """Project durable messages and prepare the next model request."""

    def __init__(
        self,
        policy: ContextBudgetPolicy | None = None,
        estimator: TokenEstimator | None = None,
        *,
        scope_id: str | None = None,
    ) -> None:
        self.policy = policy or ContextBudgetPolicy()
        self.estimator = estimator or Utf8TokenEstimator()
        self._scope_id: str | None = None
        self._messages: list[ModelMessage] | None = None
        self._saved = ContextCheckpoint(max_tool_result_tokens=self.policy.max_tool_result_tokens)
        self._stale_mask_through = self._saved.stale_mask_through
        self._token_measurement = self._saved.token_measurement
        if scope_id is not None:
            self.bind_scope(scope_id)

    def bind_scope(self, scope_id: str) -> None:
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise ContextStateError("Context scope ID must not be empty")
        if self._scope_id is None:
            self._scope_id = scope_id
        elif self._scope_id != scope_id:
            raise ContextStateError(
                f"Context manager belongs to scope {self._scope_id}, not {scope_id}"
            )

    def is_initialized(self, scope: ContextScope) -> bool:
        self.bind_scope(scope.scope_id)
        return self._messages is not None

    def message_count(self, scope: ContextScope) -> int:
        self.bind_scope(scope.scope_id)
        return len(self._messages or ())

    def build(
        self,
        session: Session,
        run: Run,
        tools: tuple[ToolDefinition, ...] = (),
        *,
        instructions: str = "",
        workspace: Path | None = None,
    ) -> ModelContext:
        """Render the current messages and authoritative Run state."""
        self.bind_scope(run.context_scope_id)
        path = workspace if workspace is not None else run.workspace(session)
        return render_context(run, path, tuple(self._messages or ()), instructions, tools)

    def prepare(
        self,
        session: Session,
        run: Run,
        tools: tuple[ToolDefinition, ...],
        *,
        instructions: str,
        workspace: Path | None = None,
    ) -> ModelContext:
        """Apply the existing tool-output pressure policy before requesting the model."""
        context = self.build(session, run, tools, instructions=instructions, workspace=workspace)
        pressure = self._measure(context, tools)
        if pressure >= self.policy.pressure_trigger_tokens:
            messages = self._messages or []
            boundary = _recent_start(messages, self.policy, self.estimator)
            while pressure > self.policy.pressure_target_tokens and self._mask_next(boundary):
                context = self.build(
                    session, run, tools, instructions=instructions, workspace=workspace,
                )
                pressure = self._measure(context, tools)
        if pressure >= self.policy.hard_input_tokens:
            raise ContextPressureError(
                "Model input remains above the hard context limit after context reduction"
            )
        return context

    def restore(
        self,
        scope: ContextScope,
        checkpoint: ContextCheckpoint | None,
        source_message_count: int,
        read_messages: Callable[[int, int], Iterable[SequencedMessage]],
    ) -> None:
        """Rebuild the flat sequence from the full transcript and saved projection metadata."""
        self.bind_scope(scope.scope_id)
        if self._messages is not None:
            raise ContextStateError("Context state is already initialized")
        saved = checkpoint or self._saved
        _validate_checkpoint(saved, source_message_count)
        messages = self._project(
            scope.scope_id, read_messages(0, source_message_count), 0,
            saved.stale_mask_through, saved.max_tool_result_tokens,
        )
        if len(messages) != source_message_count:
            raise ContextStateError("Durable history does not match its reported length")
        if saved.stale_mask_through is not None:
            sequence, index = saved.stale_mask_through
            message = messages[sequence]
            if (
                message.role != "user" or index >= len(message.content)
                or message.content[index].get("type") != "tool_result"
            ):
                raise ContextStateError("Stale mask cursor does not reference a tool result")
        self._messages = messages
        self._saved = saved
        self._stale_mask_through = saved.stale_mask_through
        self._token_measurement = saved.token_measurement

    def ingest_messages(
        self, scope: ContextScope, messages: Iterable[SequencedMessage],
    ) -> None:
        """Append a contiguous batch of committed messages without changing its source."""
        start = self.message_count(scope)
        projected = self._project(
            scope.scope_id, messages, start,
            self._stale_mask_through, self._saved.max_tool_result_tokens,
        )
        if self._messages is None:
            self._messages = projected
        else:
            self._messages.extend(projected)

    def _project(
        self, scope_id: str, messages: Iterable[SequencedMessage], start: int,
        cursor: tuple[int, int] | None, tool_result_limit: int,
    ) -> list[ModelMessage]:
        projected = []
        for sequence, item in enumerate(messages, start):
            if item.sequence != sequence:
                raise ContextStateError(
                    "Context messages must extend the durable transcript contiguously"
                )
            projected.append(project_message(
                item.message, run_id=scope_id, sequence=sequence,
                stale_mask_through=cursor, max_tool_result_tokens=tool_result_limit,
                estimator=self.estimator,
            ))
        return projected

    def pending_checkpoint(self, scope: ContextScope) -> ContextCheckpoint | None:
        count = self.message_count(scope)
        if (
            self._stale_mask_through == self._saved.stale_mask_through
            and self._token_measurement == self._saved.token_measurement
        ):
            return None
        return replace(
            self._saved, source_message_count=count, stale_mask_through=self._stale_mask_through,
            token_measurement=self._token_measurement,
        )

    def checkpoint_saved(self, scope: ContextScope, checkpoint: ContextCheckpoint) -> None:
        pending = self.pending_checkpoint(scope)
        if pending is None or replace(checkpoint, revision=pending.revision) != pending:
            raise ContextStateError("Saved context checkpoint does not match current context")
        self._saved = checkpoint

    def measure_pressure(
        self,
        session: Session,
        run: Run,
        tools: tuple[ToolDefinition, ...],
        *,
        instructions: str = "",
        workspace: Path | None = None,
    ) -> int:
        context = self.build(session, run, tools, instructions=instructions, workspace=workspace)
        return self._measure(context, tools)

    def _measure(self, context: ModelContext, tools: tuple[ToolDefinition, ...]) -> int:
        return measure_model_context(context, tools, self.estimator, self._token_measurement)

    def record_usage(
        self, scope: ContextScope, context: ModelContext,
        tools: tuple[ToolDefinition, ...], turn: ModelTurn,
    ) -> None:
        self.bind_scope(scope.scope_id)
        measurement = measure_model_turn(context, tools, turn, self.estimator)
        if measurement is not None:
            self._token_measurement = measurement

    def _mask_next(self, boundary: int) -> bool:
        if self._messages is None:
            return False
        cursor = self._stale_mask_through
        start = cursor[0] if cursor is not None else 0
        for sequence in range(start, boundary):
            message = self._messages[sequence]
            if message.role != "user":
                continue
            for index, block in enumerate(message.content):
                if block.get("type") != "tool_result" or (
                    cursor is not None and (sequence, index) <= cursor
                ):
                    continue
                block["content"] = stale_marker(sequence, block.get("is_error"))
                self._stale_mask_through = sequence, index
                return True
        return False

class ActiveContextManagers:
    """Keep one manager for each context scope in the current process."""

    def __init__(self) -> None:
        self._by_scope: dict[str, AgentContextManager] = {}

    def get(self, scope_id: str) -> AgentContextManager | None:
        return self._by_scope.get(scope_id)

    def register(self, scope_id: str, manager: AgentContextManager) -> None:
        if scope_id in self._by_scope:
            raise ContextStateError(f"Context scope {scope_id} already has a manager")
        manager.bind_scope(scope_id)
        self._by_scope[scope_id] = manager


def _recent_start(
    messages: list[ModelMessage], policy: ContextBudgetPolicy, estimator: TokenEstimator,
) -> int:
    count = len(messages)
    by_count = max(0, count - policy.protected_recent_messages)
    by_tokens, tokens = count, 0
    if policy.protected_recent_tokens:
        for index in range(count - 1, -1, -1):
            tokens += estimator.estimate_text(compact_json(messages[index].as_dict()))
            by_tokens = index
            if tokens >= policy.protected_recent_tokens:
                break
    cutoff = min(by_count, by_tokens)
    if 0 < cutoff < count and same_tool_round(messages[cutoff - 1], messages[cutoff]):
        cutoff -= 1
    return cutoff


def _validate_checkpoint(checkpoint: ContextCheckpoint, count: int) -> None:
    if any(type(value) is not int for value in (
        count, checkpoint.source_message_count, checkpoint.revision,
        checkpoint.max_tool_result_tokens,
    )) or not (
        0 <= checkpoint.source_message_count <= count
        and checkpoint.revision >= 0
        and checkpoint.max_tool_result_tokens > 0
    ):
        raise ContextStateError("Context checkpoint contains invalid metadata")
    cursor = checkpoint.stale_mask_through
    if cursor is not None and (
        len(cursor) != 2 or any(type(value) is not int for value in cursor)
        or not 0 <= cursor[0] < checkpoint.source_message_count or cursor[1] < 0
    ):
        raise ContextStateError("Context checkpoint contains an invalid stale mask cursor")
