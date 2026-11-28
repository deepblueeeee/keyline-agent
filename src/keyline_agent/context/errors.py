"""Errors raised while constructing model input."""

from keyline_agent.errors import KeylineError


class ContextStateError(KeylineError):
    """The model input cannot be reconstructed from its transcript and metadata."""


class ContextPressureError(Exception):
    """The model input remains above its hard context limit."""
