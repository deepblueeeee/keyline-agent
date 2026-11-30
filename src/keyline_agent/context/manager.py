"""Maintain the active message sequence and compaction state for one ContextScope."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

from keyline_agent.context.budget import (
    ContextBudgetPolicy,
    TokenEstimator,
    Utf8TokenEstimator,
    compact_json,
    estimate_model_context,
    measure_model_context,
    measure_model_turn,
)
from keyline_agent.context.compaction import (
    COMPACTION_ATTEMPTS,
    CompactionResult,
    compaction_request,
    recent_boundary,
    split_history,
    validate_tool_rounds,
)
from keyline_agent.context.errors import CompactionPaused, ContextPressureError, ContextStateError
from keyline_agent.context.projection import project_message
from keyline_agent.context.render import render_context, render_history
from keyline_agent.context.state import (
    ContextCheckpoint,
    ContextCompaction,
    SequencedMessage,
    text_message,
)
from keyline_agent.models.base import ModelAdapter, ToolDefinition, model_limits
from keyline_agent.models.protocol import ModelContext, ModelMessage, ModelTurn
from keyline_agent.runtime.state import ContextScope, Run, SecretHandleStatus, Session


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
        self._compaction = self._saved.compaction
        self._memory_snapshot = self._saved.memory_snapshot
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
        start = self._compaction.retained_from if self._compaction is not None else 0
        return start + len(self._messages or ())

    def build(
        self,
        session: Session,
        run: Run,
        tools: tuple[ToolDefinition, ...] = (),
        *,
        instructions: str = "",
        workspace: Path | None = None,
    ) -> ModelContext:
        """Render the current messages with a stable request header."""
        self.bind_scope(run.context_scope_id)
        path = workspace if workspace is not None else run.workspace(session)
        messages = render_history(
            tuple(self._messages or ()), self._compaction, self._memory_snapshot,
        )
        return render_context(path, messages, instructions, tools)

    async def prepare(
        self,
        session: Session,
        run: Run,
        tools: tuple[ToolDefinition, ...],
        *,
        model: ModelAdapter,
        instructions: str,
        workspace: Path | None = None,
        load_memory: Callable[[], Awaitable[str | None]] | None = None,
        save_checkpoint: Callable[[ContextCheckpoint], ContextCheckpoint] | None = None,
        emit: Callable[[str], None] | None = None,
    ) -> ModelContext:
        """Compact once under pressure and commit only after validating the new request."""
        context = self.build(session, run, tools, instructions=instructions, workspace=workspace)
        pressure = self._measure(context, tools)
        hard_limit = self.policy.hard_input_tokens
        if pressure < self.policy.pressure_trigger_tokens and pressure <= hard_limit:
            return context

        previous = self._compaction
        messages = tuple(self._messages or ())
        first = previous.retained_from if previous else 0
        count = first + len(messages)
        if previous is not None and previous.handoff_at == count:
            if pressure > hard_limit:
                raise ContextPressureError("Already compacted history exceeds the hard limit")
            return context

        validate_tool_rounds(context.messages)
        previous_cut = previous.truncation if previous else None
        boundary, cut = recent_boundary(
            messages, previous_cut, self.policy.protected_recent_tokens, self.estimator,
        )
        replaced, retained = split_history(messages, previous_cut, boundary, cut)
        if not replaced:
            raise ContextPressureError("No history can be compacted within the recent token budget")

        plan = tuple(run.plan)
        state: dict[str, object] = {
            "agent_instructions": instructions,
            "plan": [asdict(step) for step in plan],
        }
        secret_state = None
        if run.secret_handles and any(tool.name == "run_command_with_secret" for tool in tools):
            available = [
                {
                    "secret_handle": handle.secret_handle,
                    "purpose": handle.purpose,
                    "environment_variable": handle.environment_variable,
                }
                for handle in run.secret_handles if handle.status is SecretHandleStatus.AVAILABLE
            ]
            state["available_secrets"] = available
            secret_state = "\n\nAvailable Secret handles at compaction: " + compact_json(available)
        retained_from = first + boundary
        request = compaction_request(
            context, previous, replaced, retained, state, retained_from,
            self.policy.compaction_summary_tokens,
        )
        estimate_before = estimate_model_context(context, tools, self.estimator)
        limits = model_limits(model)
        output_budget = self.policy.compaction_output_tokens
        if limits is not None:
            output_budget = min(output_budget, limits.max_output_tokens)
        request = replace(request, max_tokens=output_budget)
        for attempt in range(COMPACTION_ATTEMPTS):
            if (
                limits is not None
                and estimate_model_context(request, (), self.estimator) + output_budget
                > limits.context_window_tokens
            ):
                if attempt == 0:
                    raise CompactionPaused(
                        "Compaction input exceeds the provider context limit with output reserved"
                    )
                break
            turn = await model.complete(request, ())
            if turn.stop_reason != "max_tokens":
                break
            if emit is not None:
                emit(f"Compaction output truncated (attempt {attempt + 1}, usage={turn.usage})")
            request = replace(request, messages=(*request.messages, text_message(
                "user", "The proposal was truncated. Return a shorter complete JSON object.",
            )))
        if turn.stop_reason == "max_tokens":
            if pressure <= hard_limit:
                if emit is not None:
                    emit("Compaction retries exhausted. Continuing with the existing context.")
                return context
            raise CompactionPaused("Compaction output truncated after retries")

        try:
            result = CompactionResult.from_turn(turn)
        except ContextPressureError as exc:
            raise CompactionPaused(str(exc)) from exc
        handoff = result.handoff
        if secret_state is not None:
            handoff = replace(handoff, current_state=handoff.current_state + secret_state)
        compaction = ContextCompaction(
            result.working_memory, handoff, retained_from, count, cut,
            plan_snapshot=plan, plan_run_id=run.run_id if plan else None,
        )

        def candidate_for(memory: str) -> ModelContext:
            visible = render_history(messages[boundary:], compaction, memory)
            candidate = replace(context, messages=deepcopy(visible))
            estimate_after = estimate_model_context(candidate, tools, self.estimator)
            if estimate_after > hard_limit:
                raise CompactionPaused("Compacted context exceeds the hard context limit")
            if estimate_after >= min(pressure, estimate_before):
                raise CompactionPaused("Compaction did not reduce context usage")
            return candidate

        memory = await load_memory() if load_memory is not None else None
        if memory is None:
            memory = self._memory_snapshot
        try:
            candidate = candidate_for(memory)
        except ContextPressureError as exc:
            if memory == self._memory_snapshot:
                raise
            if emit is not None:
                emit(f"Workspace memory refresh skipped: {exc}")
            memory = self._memory_snapshot
            candidate = candidate_for(memory)
        validate_tool_rounds(candidate.messages)
        summary_tokens = self.estimator.estimate_text(
            compaction.working_memory + "\n" + compaction.handoff.render()
        )
        if summary_tokens > self.policy.compaction_summary_tokens:
            raise CompactionPaused("Compaction summary exceeds its retained token limit")

        if save_checkpoint is not None:
            checkpoint = replace(
                self._saved, source_message_count=count, compaction=compaction,
                token_measurement=None, memory_snapshot=memory,
            )
            saved = save_checkpoint(checkpoint)
            _validate_saved_checkpoint(checkpoint, saved)
            self._saved = saved
        self._messages = list(messages[boundary:])
        self._compaction = compaction
        self._memory_snapshot = memory
        self._token_measurement = None
        return candidate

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
        compaction = saved.compaction
        start = compaction.retained_from if compaction else 0
        messages = self._project(
            scope.scope_id, read_messages(start, source_message_count), start,
            saved.max_tool_result_tokens,
        )
        if len(messages) != source_message_count - start:
            raise ContextStateError("Durable history does not match its reported length")
        if compaction is not None:
            try:
                validate_tool_rounds(
                    render_history(tuple(messages), compaction), allow_pending_tail=True,
                )
            except (ValueError, ContextPressureError) as exc:
                raise ContextStateError("Invalid compacted history in checkpoint") from exc
        self._messages = messages
        self._saved = saved
        self._compaction = compaction
        self._memory_snapshot = saved.memory_snapshot
        self._token_measurement = saved.token_measurement

    def ingest_messages(
        self, scope: ContextScope, messages: Iterable[SequencedMessage],
    ) -> None:
        """Append a contiguous batch of committed messages without changing its source."""
        start = self.message_count(scope)
        projected = self._project(
            scope.scope_id, messages, start, self._saved.max_tool_result_tokens,
        )
        if self._messages is None:
            self._messages = projected
        else:
            self._messages.extend(projected)

    def _project(
        self, scope_id: str, messages: Iterable[SequencedMessage], start: int,
        tool_result_limit: int,
    ) -> list[ModelMessage]:
        projected = []
        for sequence, item in enumerate(messages, start):
            if item.sequence != sequence:
                raise ContextStateError(
                    "Context messages must extend the durable transcript contiguously"
                )
            projected.append(project_message(
                item.message, run_id=scope_id, sequence=sequence,
                max_tool_result_tokens=tool_result_limit,
                estimator=self.estimator,
            ))
        return projected

    def pending_checkpoint(self, scope: ContextScope) -> ContextCheckpoint | None:
        count = self.message_count(scope)
        if (
            self._compaction == self._saved.compaction
            and self._memory_snapshot == self._saved.memory_snapshot
            and self._token_measurement == self._saved.token_measurement
        ):
            return None
        return replace(
            self._saved, source_message_count=count, compaction=self._compaction,
            token_measurement=self._token_measurement, memory_snapshot=self._memory_snapshot,
        )

    def checkpoint_saved(self, scope: ContextScope, checkpoint: ContextCheckpoint) -> None:
        pending = self.pending_checkpoint(scope)
        if pending is None:
            raise ContextStateError("Saved context checkpoint does not match current context")
        _validate_saved_checkpoint(pending, checkpoint)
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


def _validate_saved_checkpoint(expected: ContextCheckpoint, saved: ContextCheckpoint) -> None:
    if replace(saved, revision=expected.revision) != expected:
        raise ContextStateError("Saved context checkpoint does not match current context")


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
    compaction = checkpoint.compaction
    if compaction is not None and compaction.handoff_at > checkpoint.source_message_count:
        raise ContextStateError("Handoff position exceeds the checkpoint transcript boundary")
