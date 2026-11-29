"""Errors raised while constructing model input."""

from keyline_agent.errors import KeylineError


class ContextStateError(KeylineError):
    """The model input cannot be reconstructed from its transcript and metadata."""


class ContextPressureError(Exception):
    """Context pressure cannot be resolved with a usable compaction."""


class CompactionOutputTruncated(ContextPressureError):
    """Compaction needs another attempt before the agent can continue."""
