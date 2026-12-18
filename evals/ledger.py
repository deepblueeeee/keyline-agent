"""Capture evaluation model requests and compaction outcomes outside the runtime."""

from __future__ import annotations

import asyncio
import json
import os
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4

from keyline_agent.context.budget import ContextBudgetPolicy, estimate_model_context
from keyline_agent.context.compaction import COMPACTION_PROMPT, CompactionResult
from keyline_agent.context.errors import ContextPressureError
from keyline_agent.context.manager import AgentContextManager
from keyline_agent.models.base import ModelAdapter, ModelLimits, ToolDefinition, model_limits
from keyline_agent.models.errors import ModelProviderError
from keyline_agent.models.protocol import ModelContext, ModelTurn
from keyline_agent.runtime.progress import current_run

from .tool_observations import visible_context

COMPACTION_FORMAT = "working-memory-handoff-v1"


@contextmanager
def trial_state(directory: Path) -> Iterator[None]:
    """Bind process-local state for one serial evaluation or resume."""
    previous = os.environ.get("KEYLINE_HOME")
    os.environ["KEYLINE_HOME"] = str(directory.resolve())
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("KEYLINE_HOME", None)
        else:
            os.environ["KEYLINE_HOME"] = previous


def read_records(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


class BudgetedModel:
    def __init__(
        self, model: ModelAdapter, ledger: Path, request_limit: int, *,
        run_id: str | None = None, model_name: str | None = None,
    ) -> None:
        self.model = model
        self.ledger = ledger
        self.request_limit = request_limit
        self.run_id = run_id or uuid4().hex
        self.model_name = model_name
        self.requests = 0
        self.responses_with_usage = 0
        self.usage: Counter[str] = Counter()
        self.recorded_tool_definitions = False
        self.compaction_record: dict[str, Any] | None = None
        self.observe_compaction = False

    @property
    def limits(self) -> ModelLimits | None:
        return model_limits(self.model)

    def write(self, record: dict[str, Any]) -> None:
        with self.ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

    async def complete(self, context: ModelContext, tools: tuple[ToolDefinition, ...]) -> ModelTurn:
        if self.requests >= self.request_limit:
            raise ModelProviderError("Evaluation model request budget exhausted")
        self.requests += 1
        purpose = "compaction" if context.system_prompt == COMPACTION_PROMPT and not tools else (
            "agent"
        )
        record: dict[str, Any] = {
            "run_id": self.run_id, "model": self.model_name,
            "request": self.requests, "purpose": purpose, "usage": None,
        }
        started = monotonic()
        try:
            if purpose == "compaction":
                record["compaction"] = {
                    "format": COMPACTION_FORMAT,
                    "input": json.loads(context.messages[0].content[0]["text"]),
                    "output": None,
                    "max_tokens": context.max_tokens,
                }
            turn = await self.model.complete(context, tools)
            record["stop_reason"] = turn.stop_reason
            if purpose == "compaction" and turn.stop_reason != "max_tokens":
                try:
                    output = CompactionResult.from_turn(turn)
                except ContextPressureError as exc:
                    record["compaction"]["response_error"] = str(exc)
                else:
                    record["compaction"]["output"] = asdict(output)
            if (
                purpose == "agent" and turn.stop_reason != "max_tokens"
                and (run := current_run()) is not None and turn.tool_calls
            ):
                # The eval runner uses a single agent with a fixed tool registry.
                if not self.recorded_tool_definitions:
                    record["tool_definitions"] = [tool.as_anthropic() for tool in tools]
                    self.recorded_tool_definitions = True
                record["tool_decision"] = {
                    "turn": run.model_turns + 1,
                    "calls": [asdict(call) for call in turn.tool_calls],
                    **visible_context(context),
                }
            if turn.usage is not None:
                counts = asdict(turn.usage)
                self.usage.update(counts)
                self.responses_with_usage += 1
                record["usage"] = counts
            return turn
        except (Exception, asyncio.CancelledError) as exc:
            record["error"] = type(exc).__name__
            raise
        finally:
            record["seconds"] = round(monotonic() - started, 3)
            if "compaction" in record:
                record["compaction"]["seconds"] = record["seconds"]
                if record.get("stop_reason") == "max_tokens":
                    record["compaction"]["outcome"] = "truncated"
                    self.write(record)
                elif record.get("error") == "ModelTimeoutError":
                    record["compaction"].update(
                        outcome="rejected", runtime_error=record["error"],
                    )
                    self.write(record)
                elif self.observe_compaction:
                    self.compaction_record = record
                else:
                    self.write(record)
            else:
                self.write(record)


class CapturedContextManager(AgentContextManager):
    """Record the original view and the outcome of Runtime's prepare/commit."""

    def __init__(self, policy: ContextBudgetPolicy, observer: BudgetedModel) -> None:
        super().__init__(policy=policy)
        self.observer = observer
        self.before: tuple[ModelContext, tuple[ToolDefinition, ...]] | None = None

    def build(self, session, run, tools=(), **kwargs) -> ModelContext:
        context = super().build(session, run, tools, **kwargs)
        if self.observer.observe_compaction:
            self.before = context, tools
        return context

    async def prepare(self, *args, **kwargs) -> ModelContext:
        self.observer.observe_compaction = True
        after = None
        outcome = "committed" if kwargs.get("save_checkpoint") else "accepted"
        error = None
        try:
            after = await super().prepare(*args, **kwargs)
            return after
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit) as exc:
            outcome, error = "interrupted", type(exc).__name__
            raise
        except Exception as exc:
            outcome, error = "rejected", type(exc).__name__
            if isinstance(exc, ContextPressureError):
                error = str(exc)
            raise
        finally:
            self.observer.observe_compaction = False
            record, self.observer.compaction_record = self.observer.compaction_record, None
            before, self.before = self.before, None
            if record is not None and before is not None:
                context, tools = before
                record["compaction"].update(
                    outcome=outcome,
                    runtime_error=error,
                    before_input_estimate=estimate_model_context(context, tools, self.estimator),
                    after_input_estimate=(
                        None if after is None
                        else estimate_model_context(after, tools, self.estimator)
                    ),
                )
                self.observer.write(record)
