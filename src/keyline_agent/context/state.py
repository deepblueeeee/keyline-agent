"""Durable transcript positions and metadata for rebuilding the model input."""

from __future__ import annotations

from dataclasses import dataclass

from keyline_agent.context.budget import ContextTokenMeasurement
from keyline_agent.models.protocol import ModelMessage


@dataclass(frozen=True, slots=True)
class SequencedMessage:
    """A raw message paired with its durable sequence in a ContextScope."""

    sequence: int
    message: ModelMessage


@dataclass(frozen=True, slots=True)
class ContextCheckpoint:
    """The projection settings and measurement saved at a transcript boundary."""

    source_message_count: int = 0
    stale_mask_through: tuple[int, int] | None = None
    max_tool_result_tokens: int = 16_000
    revision: int = 0
    token_measurement: ContextTokenMeasurement | None = None
