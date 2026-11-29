"""Runtime execution state for sessions, runs, tools, and dependencies."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from secrets import token_urlsafe
from typing import Any
from uuid import uuid4

from keyline_agent.runtime.errors import InvalidStateTransitionError


class RunStatus(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    WAITING = "waiting"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class PlanStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


@dataclass(frozen=True, slots=True)
class PlanStep:
    text: str
    status: PlanStatus

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Plan steps need non-empty text")
        object.__setattr__(self, "text", self.text.strip())
        object.__setattr__(self, "status", PlanStatus(self.status))


def parse_plan(value: object) -> list[PlanStep]:
    if not isinstance(value, list):
        raise ValueError("Plan must be an array")
    if any(not isinstance(step, dict) or step.keys() != {"text", "status"} for step in value):
        raise ValueError("Plan steps need text and status")
    return [PlanStep(**step) for step in value]


class ToolRunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


class WorktreeStatus(StrEnum):
    PLANNED = "planned"
    ACTIVE = "active"
    SAVED = "saved"
    INTEGRATING = "integrating"
    INTEGRATED = "integrated"
    ABANDONED = "abandoned"


@dataclass(frozen=True, slots=True)
class WorkspaceBinding:
    """A Run uses the session workspace, or the worktree owned by another Run."""

    worktree_owner_id: str | None = None


@dataclass(frozen=True, slots=True)
class Worktree:
    owner_run_id: str
    repository: Path
    path: Path
    base_commit: str
    branch: str
    main_ref: str
    status: WorktreeStatus = WorktreeStatus.PLANNED
    saved_commit: str | None = None
    integration_head: str | None = None
    integration_commit: str | None = None
    cleanup_pending: bool = False
    cleaned: bool = False
    directory_identity: tuple[int, int] | None = None

    @property
    def ready_for_cleanup(self) -> bool:
        return self.status in {WorktreeStatus.INTEGRATED, WorktreeStatus.ABANDONED}

    @property
    def accepts_bindings(self) -> bool:
        return not (self.ready_for_cleanup or self.cleanup_pending or self.cleaned)


class ReplayPolicy(StrEnum):
    AUTO = "auto"
    MANUAL = "manual"


class DependencyKind(StrEnum):
    TEXT = "text"
    SECRET = "secret"


class DependencyStatus(StrEnum):
    OPEN = "open"
    SATISFIED = "satisfied"
    LOST = "lost"


class SecretHandleStatus(StrEnum):
    REQUESTED = "requested"
    AVAILABLE = "available"
    CONSUMED = "consumed"
    LOST = "lost"


_RUN_TRANSITIONS = {
    RunStatus.CREATED: {RunStatus.RUNNING, RunStatus.CANCELLED},
    RunStatus.RUNNING: {
        RunStatus.WAITING,
        RunStatus.PAUSED,
        RunStatus.COMPLETED,
        RunStatus.FAILED,
        RunStatus.CANCELLED,
    },
    RunStatus.WAITING: {
        RunStatus.RUNNING,
        RunStatus.FAILED,
        RunStatus.CANCELLED,
    },
    RunStatus.PAUSED: {RunStatus.RUNNING},
    RunStatus.COMPLETED: set(),
    RunStatus.FAILED: set(),
    RunStatus.CANCELLED: set(),
}

_DEPENDENCY_TRANSITIONS = {
    DependencyStatus.OPEN: {DependencyStatus.SATISFIED, DependencyStatus.LOST},
    DependencyStatus.SATISFIED: {DependencyStatus.LOST},
    DependencyStatus.LOST: set(),
}

_SECRET_HANDLE_TRANSITIONS = {
    SecretHandleStatus.REQUESTED: {
        SecretHandleStatus.AVAILABLE,
        SecretHandleStatus.LOST,
    },
    SecretHandleStatus.AVAILABLE: {
        SecretHandleStatus.REQUESTED,
        SecretHandleStatus.CONSUMED,
        SecretHandleStatus.LOST,
    },
    SecretHandleStatus.CONSUMED: set(),
    SecretHandleStatus.LOST: set(),
}


def utc_now() -> str:
    """Return a sortable UTC timestamp suitable for SQLite text columns."""
    return datetime.now(UTC).isoformat()

_TOOL_RUN_TRANSITIONS = {
    ToolRunStatus.PENDING: {ToolRunStatus.RUNNING},
    ToolRunStatus.RUNNING: {
        ToolRunStatus.SUCCEEDED,
        ToolRunStatus.FAILED,
        ToolRunStatus.UNKNOWN,
    },
    ToolRunStatus.SUCCEEDED: set(),
    ToolRunStatus.FAILED: set(),
    ToolRunStatus.UNKNOWN: {ToolRunStatus.RUNNING},
}


@dataclass(slots=True, frozen=True)
class ToolResult:
    ok: bool
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None


@dataclass(slots=True)
class ToolRun:
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    model_turn: int = 0
    replay_policy: ReplayPolicy = ReplayPolicy.MANUAL
    tool_run_id: str = field(default_factory=lambda: str(uuid4()))
    status: ToolRunStatus = ToolRunStatus.PENDING
    result: ToolResult | None = None

    def transition(self, target: ToolRunStatus) -> None:
        if self.status is ToolRunStatus.UNKNOWN and self.replay_policy is ReplayPolicy.MANUAL:
            raise InvalidStateTransitionError("Unknown non-idempotent tool cannot be replayed")
        if target not in _TOOL_RUN_TRANSITIONS[self.status]:
            raise InvalidStateTransitionError(
                f"Cannot transition tool run from {self.status} to {target}"
            )
        self.status = target


@dataclass(slots=True)
class Dependency:
    tool_call_id: str
    prompt: str
    dependency_id: str = field(default_factory=lambda: str(uuid4()))
    kind: DependencyKind = DependencyKind.TEXT
    status: DependencyStatus = DependencyStatus.OPEN
    created_at: str = field(default_factory=utc_now)
    resolved_at: str | None = None

    def transition(self, target: DependencyStatus) -> None:
        if target not in _DEPENDENCY_TRANSITIONS[self.status]:
            raise InvalidStateTransitionError(
                f"Cannot transition dependency from {self.status} to {target}"
            )
        self.status = target


@dataclass(slots=True)
class SecretHandle:
    dependency_id: str
    purpose: str
    consumer: str
    environment_variable: str
    secret_handle: str = field(
        default_factory=lambda: f"secret_{token_urlsafe(24)}"
    )
    status: SecretHandleStatus = SecretHandleStatus.REQUESTED
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)

    def transition(self, target: SecretHandleStatus) -> None:
        if target not in _SECRET_HANDLE_TRANSITIONS[self.status]:
            raise InvalidStateTransitionError(
                f"Cannot transition secret handle from {self.status} to {target}"
            )
        self.status = target
        self.updated_at = utc_now()


@dataclass(slots=True)
class Session:
    workspace: Path
    session_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    context_scope: ContextScope = field(init=False)

    def __post_init__(self) -> None:
        self.context_scope = ContextScope(self.session_id, self.session_id)


@dataclass(frozen=True, slots=True)
class ContextScope:
    """One message stream and the last run that extended it."""

    scope_id: str
    session_id: str
    tail_run_id: str | None = None

    def owns(self, run: Run) -> bool:
        """Whether a run belongs to this session's message stream."""
        return run.session_id == self.session_id and run.context_scope_id == self.scope_id

    def is_tail(self, run: Run) -> bool:
        """Whether the run can continue writing to this stream."""
        return self.owns(run) and self.tail_run_id == run.run_id

    def new_run(
        self,
        *,
        sequence: int,
        model_name: str,
        max_steps: int,
        agent_spec_id: str,
    ) -> Run:
        """Build the next run in this stream without copying its history."""
        return Run(
            session_id=self.session_id,
            sequence=sequence,
            previous_run_id=self.tail_run_id,
            agent_spec_id=agent_spec_id,
            context_scope_id=self.scope_id,
            model_name=model_name,
            max_steps=max_steps,
        )

    def advance(self, run: Run) -> ContextScope:
        """Validate the stream predecessor and return its new durable head."""
        if not self.owns(run):
            raise InvalidStateTransitionError("Run does not belong to this context scope")
        if run.previous_run_id != self.tail_run_id:
            raise InvalidStateTransitionError("Run does not follow the context scope tail")
        return ContextScope(self.scope_id, self.session_id, run.run_id)


@dataclass(slots=True)
class Run:
    session_id: str
    agent_spec_id: str
    run_id: str = field(default_factory=lambda: str(uuid4()))
    sequence: int = 1
    previous_run_id: str | None = None
    parent_run_id: str | None = None
    delegation_tool_call_id: str | None = None
    context_scope_id: str = ""
    status: RunStatus = RunStatus.CREATED
    plan: list[PlanStep] = field(default_factory=list)
    tool_runs: list[ToolRun] = field(default_factory=list)
    dependencies: list[Dependency] = field(default_factory=list)
    secret_handles: list[SecretHandle] = field(default_factory=list)
    final_summary: str | None = None
    error: str | None = None
    model_name: str = ""
    model_turns: int = 0
    max_steps: int = 0
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    workspace_binding: WorkspaceBinding = field(default_factory=WorkspaceBinding)

    def workspace(self, session: Session, worktree: Worktree | None = None) -> Path:
        if not self.workspace_binding.worktree_owner_id:
            return session.workspace
        if worktree is None or worktree.owner_run_id != self.workspace_binding.worktree_owner_id:
            raise InvalidStateTransitionError("Run has no matching worktree")
        return worktree.path

    def __post_init__(self) -> None:
        if not isinstance(self.agent_spec_id, str) or not self.agent_spec_id.strip():
            raise ValueError("Run must have an agent spec ID")
        if not self.context_scope_id:
            self.context_scope_id = (
                str(uuid4()) if self.parent_run_id is not None else self.session_id
            )

    def transition(self, target: RunStatus) -> None:
        if target not in _RUN_TRANSITIONS[self.status]:
            raise InvalidStateTransitionError(
                f"Cannot transition run from {self.status} to {target}"
            )
        self.status = target

    def dependency_by_id(self, dependency_id: str) -> Dependency | None:
        """Return the dependency identified within this run, if present."""
        return next(
            (
                dependency
                for dependency in self.dependencies
                if dependency.dependency_id == dependency_id
            ),
            None,
        )

    def secret_handle_by_id(self, secret_handle: str) -> SecretHandle | None:
        """Return opaque Secret metadata owned by this run, if present."""
        return next(
            (
                handle
                for handle in self.secret_handles
                if handle.secret_handle == secret_handle
            ),
            None,
        )

    def add_dependency(self, dependency: Dependency) -> None:
        """Associate a dependency with this run."""
        if self.dependency_by_id(dependency.dependency_id) is not None:
            raise InvalidStateTransitionError(
                f"Dependency {dependency.dependency_id} already belongs to run {self.run_id}"
            )
        self.dependencies.append(dependency)

    def add_tool_run(self, tool_run: ToolRun) -> None:
        """Associate an executed tool action with this run."""
        if any(
            existing.tool_run_id == tool_run.tool_run_id
            for existing in self.tool_runs
        ):
            raise InvalidStateTransitionError(
                f"Tool run {tool_run.tool_run_id} already belongs to run {self.run_id}"
            )
        self.tool_runs.append(tool_run)

    def add_secret_handle(
        self, dependency: Dependency, secret_handle: SecretHandle
    ) -> None:
        """Associate opaque Secret metadata with a SECRET dependency."""
        owned_dependency = self.dependency_by_id(dependency.dependency_id)
        if owned_dependency is None:
            raise InvalidStateTransitionError(
                f"Dependency {dependency.dependency_id} does not belong to run {self.run_id}"
            )
        if owned_dependency.kind is not DependencyKind.SECRET:
            raise InvalidStateTransitionError(
                f"Dependency {dependency.dependency_id} is not a secret dependency"
            )
        if secret_handle.dependency_id != owned_dependency.dependency_id:
            raise InvalidStateTransitionError(
                f"Secret handle {secret_handle.secret_handle} is bound to dependency "
                f"{secret_handle.dependency_id}, not {owned_dependency.dependency_id}"
            )
        if self.secret_handle_by_id(secret_handle.secret_handle) is not None:
            raise InvalidStateTransitionError(
                f"Secret handle {secret_handle.secret_handle} already belongs to run "
                f"{self.run_id}"
            )
        if self.secret_handle_for(owned_dependency) is not None:
            raise InvalidStateTransitionError(
                f"Dependency {owned_dependency.dependency_id} already has a secret handle"
            )
        self.secret_handles.append(secret_handle)

    def secret_handle_for(self, dependency: Dependency) -> SecretHandle | None:
        """Return the opaque Secret metadata associated with a dependency."""
        owned_dependency = self.dependency_by_id(dependency.dependency_id)
        if owned_dependency is None:
            raise InvalidStateTransitionError(
                f"Dependency {dependency.dependency_id} does not belong to run {self.run_id}"
            )
        return next(
            (
                handle
                for handle in self.secret_handles
                if handle.dependency_id == owned_dependency.dependency_id
            ),
            None,
        )

    def open_dependencies(self) -> tuple[Dependency, ...]:
        return tuple(
            dependency
            for dependency in self.dependencies
            if dependency.status is DependencyStatus.OPEN
        )
