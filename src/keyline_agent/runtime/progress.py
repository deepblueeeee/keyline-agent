"""Run identity shared by progress output and process-local input requests."""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from keyline_agent.runtime.state import Run, RunStatus

_CURRENT_RUN: ContextVar[Run | None] = ContextVar("current_run", default=None)


@contextmanager
def run_identity(run: Run) -> Iterator[None]:
    token = _CURRENT_RUN.set(run)
    try:
        yield
    finally:
        _CURRENT_RUN.reset(token)


def current_run() -> Run | None:
    return _CURRENT_RUN.get()


def format_run_message(
    run: Run, message: str, *, waiting: str | None = None, verbose: bool = False,
) -> str:
    if not verbose:
        if run.parent_run_id is None:
            return message
        return f"[{run.agent_spec_id} {run.run_id[:8]}] {message}"
    status = "waiting" if waiting else run.status.value
    prefix = f"[agent={run.agent_spec_id} run={run.run_id} status={status}"
    prefix += f" wait={waiting}]" if waiting else "]"
    return "\n".join(f"{prefix} {line}" for line in message.splitlines() or [""])


@dataclass(frozen=True, slots=True)
class RunReporter:
    run: Run
    sink: Callable[[str], None]
    verbose: bool = True

    def __call__(self, message: str) -> None:
        waiting = None
        if self.verbose and self.run.status is RunStatus.WAITING:
            waiting = ",".join(sorted({d.kind.value for d in self.run.open_dependencies()}))
            waiting = waiting or "children"
        self.sink(format_run_message(self.run, message, waiting=waiting, verbose=self.verbose))


def bind_reporter(emit: Callable[[str], None], run: Run) -> Callable[[str], None]:
    return RunReporter(run, emit.sink, emit.verbose) if isinstance(emit, RunReporter) else emit


def emit_detail(
    emit: Callable[[str], None], message: str, *, summary: str | None = None,
) -> None:
    if not isinstance(emit, RunReporter) or emit.verbose:
        emit(message)
    elif summary is not None:
        emit(summary)


def emit_tool_results(
    emit: Callable[[str], None], outcomes: Iterable[tuple[str, bool]],
) -> None:
    if not isinstance(emit, RunReporter) or emit.verbose:
        for name, ok in outcomes:
            emit(f"Tool {name}: {'succeeded' if ok else 'failed'}")
        return
    labels = {
        "list_files": "Listed files",
        "read_file": "Read files",
        "search_files": "Searched files",
        "write_file": "Wrote files",
        "edit_file": "Edited files",
        "run_tests": "Tests passed",
        "run_shell": "Command completed",
        "run_command_with_secret": "Secret command completed",
    }
    actions = []
    for (name, ok), count in Counter(outcomes).items():
        action = labels.get(name, f"{name} completed") if ok else f"{name} failed"
        actions.append(f"{action} ({count} calls)" if count > 1 else action)
    if actions:
        emit("• " + " · ".join(actions))
