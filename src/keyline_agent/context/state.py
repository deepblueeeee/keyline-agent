"""Durable transcript positions and metadata for rebuilding the model input."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Literal

from keyline_agent.context.budget import ContextTokenMeasurement
from keyline_agent.models.protocol import ModelMessage
from keyline_agent.runtime.state import PlanStep


@dataclass(frozen=True, slots=True)
class SequencedMessage:
    """A raw message paired with its durable sequence in a ContextScope."""

    sequence: int
    message: ModelMessage


@dataclass(frozen=True, slots=True)
class Handoff:
    """A snapshot of what the next agent needs to continue the current task."""

    objective: str
    constraints: str
    current_state: str
    findings: str
    decisions: str
    pitfalls: str
    next_actions: str
    verification: str

    def __post_init__(self) -> None:
        if any(not isinstance(getattr(self, field.name), str) for field in fields(self)):
            raise ValueError("Handoff fields must be strings")
        if not self.objective.strip() or not self.current_state.strip():
            raise ValueError("Handoff needs an objective and current state")

    def render(self) -> str:
        lines = ["Handoff (recorded during context compaction)"]
        for field in fields(self):
            value = getattr(self, field.name).strip()
            if value:
                lines.append(f"{field.name.replace('_', ' ').capitalize()}: {value}")
        return "\n".join(lines)


def plain_text(message: ModelMessage) -> str | None:
    if message.content and all(
        block.keys() == {"type", "text"}
        and block["type"] == "text"
        and isinstance(block["text"], str)
        for block in message.content
    ):
        return "\n".join(block["text"] for block in message.content)
    return None


def text_message(role: Literal["user", "assistant"], text: str) -> ModelMessage:
    return ModelMessage(role, ({"type": "text", "text": text},))


@dataclass(frozen=True, slots=True)
class TextRetention:
    """Code point counts kept from either end of the first retained message."""

    head: int
    tail: int

    def __post_init__(self) -> None:
        if any(type(value) is not int or value <= 0 for value in (self.head, self.tail)):
            raise ValueError("Truncated text must retain both ends")

    def apply(self, message: ModelMessage) -> ModelMessage:
        text = plain_text(message)
        if text is None or self.head + self.tail >= len(text):
            raise ValueError("Truncation does not match a plain transcript text message")
        visible = text[:self.head] + "\n[... middle compacted ...]\n" + text[-self.tail:]
        return replace(message, content=({"type": "text", "text": visible},))


@dataclass(frozen=True, slots=True)
class ContextCompaction:
    """Replace the transcript prefix and anchor the handoff after a transcript offset."""

    working_memory: str
    handoff: Handoff
    retained_from: int
    handoff_at: int
    truncation: TextRetention | None = None
    plan_snapshot: tuple[PlanStep, ...] = ()
    plan_run_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.working_memory, str) or not self.working_memory.strip():
            raise ValueError("Working Memory must be non-empty text")
        if any(type(value) is not int for value in (self.retained_from, self.handoff_at)) or not (
            0 <= self.retained_from <= self.handoff_at and self.handoff_at > 0
        ):
            raise ValueError("Invalid compaction boundaries")
        if self.truncation is not None and self.retained_from == self.handoff_at:
            raise ValueError("Truncation requires a retained message")
        if not isinstance(self.handoff, Handoff) or (
            self.truncation is not None and not isinstance(self.truncation, TextRetention)
        ):
            raise ValueError("Invalid compaction data")
        if self.plan_snapshot:
            if not isinstance(self.plan_run_id, str) or not self.plan_run_id.strip():
                raise ValueError("A compaction plan must identify its run")
        elif self.plan_run_id is not None:
            raise ValueError("An empty compaction plan has no owning run")


@dataclass(frozen=True, slots=True)
class ContextCheckpoint:
    """The active view recipe and usage calibration saved at a transcript boundary."""

    source_message_count: int = 0
    max_tool_result_tokens: int = 16_000
    revision: int = 0
    token_measurement: ContextTokenMeasurement | None = None
    compaction: ContextCompaction | None = None
    memory_snapshot: str = ""
