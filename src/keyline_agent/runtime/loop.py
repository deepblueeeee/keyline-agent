"""Session-first ReAct loop with durable dependencies and resumption."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from keyline_agent.context import ContextBudgetPolicy, ContextPressureError
from keyline_agent.context.errors import CompactionPaused
from keyline_agent.context.manager import ActiveContextManagers, AgentContextManager
from keyline_agent.context.state import ContextCheckpoint
from keyline_agent.errors import KeylineError
from keyline_agent.memory.workspace import WorkspaceMemoryError, snapshot_memory
from keyline_agent.models.base import ModelAdapter, ToolDefinition
from keyline_agent.models.errors import ModelProtocolError, ModelTimeoutError
from keyline_agent.models.protocol import ModelContext, ModelMessage, ToolCall
from keyline_agent.runtime.agents import AgentSpec, model_name_for_run
from keyline_agent.runtime.errors import (
    AgentLoopError,
    ToolOutcomeUnknownError,
    UserCancelledError,
)
from keyline_agent.runtime.persistence import RunStore
from keyline_agent.runtime.progress import emit_detail, emit_tool_results
from keyline_agent.runtime.scheduler import CooperativeScheduler, run_blocking
from keyline_agent.runtime.secret_dependencies import reissue_lost_secret_dependencies
from keyline_agent.runtime.state import (
    Dependency,
    DependencyKind,
    Run,
    RunStatus,
    SecretHandle,
    Session,
    ToolResult,
)
from keyline_agent.runtime.tool_execution import execute_tool_call
from keyline_agent.runtime.workspaces import bound_worktree
from keyline_agent.storage.errors import StorageError
from keyline_agent.tools import (
    ASK_USER_TOOL,
    DELEGATE_TOOL,
    PLAN_TOOL,
    REQUEST_SECRET_TOOL,
    handle_plan,
    prepare_secret_dependency,
    prepare_text_dependency,
    runtime_tool_definitions,
)
from keyline_agent.tools.memory import MEMORY_WRITE_TOOLS
from keyline_agent.tools.registry import ToolRegistry
from keyline_agent.tools.secret_command import SecretCommandRunner
from keyline_agent.tools.worktree import WORKTREE_TOOL_NAMES
from keyline_agent.worktrees.manager import WorktreeManager

if TYPE_CHECKING:
    from keyline_agent.runtime.delegation import DelegationRuntime

EmitCallback = Callable[[str], None]


def context_manager_for_run(
    active: ActiveContextManagers,
    run: Run,
    agent_spec: AgentSpec,
) -> AgentContextManager:
    """Configure the manager owned by this run's context stream."""
    manager = active.get(run.context_scope_id)
    if manager is None:
        manager = AgentContextManager(
            policy=agent_spec.default_budget,
            scope_id=run.context_scope_id,
        )
        active.register(run.context_scope_id, manager)
    return manager


def _load_memory_snapshot(workspace: Path, emit: EmitCallback, *, operation: str) -> str | None:
    try:
        return snapshot_memory(workspace)
    except WorkspaceMemoryError as exc:
        emit(f"Workspace memory {operation} skipped: {exc}")
        return None


def initial_context_checkpoint(
    workspace: Path, policy: ContextBudgetPolicy, emit: EmitCallback,
) -> ContextCheckpoint:
    """Pin the new scope's projection limit and read its live memory in a blocking worker."""
    memory = _load_memory_snapshot(workspace, emit, operation="initialization")
    return ContextCheckpoint(
        max_tool_result_tokens=policy.max_tool_result_tokens, memory_snapshot=memory or "",
    )


def _tool_allowed(run: Run, name: str, allowed_tools: frozenset[str]) -> bool:
    return name in allowed_tools and (
        run.parent_run_id is None or name not in MEMORY_WRITE_TOOLS
    )


def _result_content(result: ToolResult) -> str:
    return json.dumps(
        {
            "ok": result.ok,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exit_code": result.exit_code,
        },
        ensure_ascii=False,
    )


def _validate_turn_tool_calls(
    content: tuple[dict[str, Any], ...], calls: tuple[ToolCall, ...]
) -> None:
    content_ids = [block.get("id") for block in content if block.get("type") == "tool_use"]
    call_ids = [call.id for call in calls]
    if content_ids != call_ids:
        raise ModelProtocolError("Model tool calls do not match assistant content blocks")
    if len(call_ids) != len(set(call_ids)):
        raise ModelProtocolError("Model returned duplicate tool call IDs")


def _append_tool_results(
    pending_messages: list[ModelMessage],
    run: Run,
    calls: tuple[ToolCall, ...],
    results: tuple[ToolResult, ...],
) -> None:
    pending_messages.append(
        ModelMessage(
            role="user",
            content=tuple(
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": _result_content(result),
                    "is_error": not result.ok,
                }
                for call, result in zip(calls, results, strict=True)
            ),
            run_id=run.run_id,
        )
    )


async def _execute_tool_calls(
    session: Session,
    run: Run,
    calls: tuple[ToolCall, ...],
    registry: ToolRegistry,
    secret_command_runner: SecretCommandRunner | None,
    emit: EmitCallback,
    store: RunStore,
    pending_messages: list[ModelMessage],
    scheduler: CooperativeScheduler,
    worktrees: WorktreeManager | None,
    allowed_tools: frozenset[str],
) -> tuple[ToolResult, ...]:
    results: list[ToolResult] = []
    for index, call in enumerate(calls):
        try:
            allowed = _tool_allowed(run, call.name, allowed_tools)
            if call.name == PLAN_TOOL.name:
                if allowed:
                    result = handle_plan(run, call)
                    store.checkpoint_run(session, run)
                else:
                    result = ToolResult(False, stderr="Tool is no longer allowed for this agent")
            else:
                result = await execute_tool_call(
                    session, run, call, registry, secret_command_runner, emit, store, scheduler,
                    worktrees=worktrees, allowed=allowed,
                )
            results.append(result)
        except Exception as exc:
            results.append(
                ToolResult(
                    ok=False,
                    stderr=(
                        str(exc)
                        if isinstance(exc, ToolOutcomeUnknownError)
                        else f"Tool execution interrupted ({type(exc).__name__})"
                    ),
                )
            )
            results.extend(
                ToolResult(
                    ok=False,
                    stderr="Tool was not executed because an earlier call was interrupted",
                )
                for _call in calls[index + 1 :]
            )
            _append_tool_results(pending_messages, run, calls, tuple(results))
            raise
    return tuple(results)


def _sync_context(
    run: Run,
    store: RunStore,
    context_manager: AgentContextManager,
) -> None:
    scope = store.load_context_scope(run.context_scope_id)
    if not context_manager.is_initialized(scope):
        end = store.message_count(run.context_scope_id)
        context_manager.restore(
            scope,
            store.load_context_checkpoint(run.context_scope_id),
            end,
            lambda start, stop: store.read_messages(run.context_scope_id, start, stop),
        )
        return
    start = context_manager.message_count(scope)
    end = store.message_count(run.context_scope_id)
    if start > end:
        raise AgentLoopError("Context view is ahead of the durable transcript")
    context_manager.ingest_messages(scope, store.read_messages(run.context_scope_id, start, end))


async def _prepare_model_context(
    session: Session,
    run: Run,
    model: ModelAdapter,
    tools: tuple[ToolDefinition, ...],
    instructions: str,
    store: RunStore,
    context_manager: AgentContextManager,
    workspace: Path,
    emit: EmitCallback,
) -> ModelContext:
    """Prepare the next request and persist any accepted compaction before using it."""
    scope = store.load_context_scope(run.context_scope_id)
    if not scope.is_tail(run):
        raise AgentLoopError("Only the context scope tail run can make model requests")
    return await context_manager.prepare(
        session,
        run,
        tools,
        model=model,
        instructions=instructions,
        workspace=workspace,
        load_memory=lambda: run_blocking(
            lambda: _load_memory_snapshot(session.workspace, emit, operation="refresh")
        ),
        save_checkpoint=lambda checkpoint: store.save_context_checkpoint(
            run.context_scope_id, checkpoint,
        ),
        emit=emit,
    )


def _checkpoint(
    session: Session,
    run: Run,
    store: RunStore,
    context_manager: AgentContextManager,
    pending_messages: list[ModelMessage],
) -> None:
    appended = store.checkpoint_run(session, run, tuple(pending_messages))
    pending_messages.clear()
    scope = store.load_context_scope(run.context_scope_id)
    context_manager.ingest_messages(scope, appended)
    checkpoint = context_manager.pending_checkpoint(scope)
    if checkpoint is not None:
        saved = store.save_context_checkpoint(run.context_scope_id, checkpoint)
        context_manager.checkpoint_saved(scope, saved)


def _create_wait_dependencies(
    run: Run,
    calls: tuple[ToolCall, ...],
    pending_messages: list[ModelMessage],
) -> tuple[Dependency, ...]:
    prepared: list[tuple[Dependency, SecretHandle | None] | ToolResult] = []
    for call in calls:
        if call.name == ASK_USER_TOOL.name:
            text_dependency = prepare_text_dependency(call)
            prepared.append(
                text_dependency
                if isinstance(text_dependency, ToolResult)
                else (text_dependency, None)
            )
        else:
            prepared.append(prepare_secret_dependency(call))

    if any(isinstance(item, ToolResult) for item in prepared):
        rejected_results = tuple(
            item
            if isinstance(item, ToolResult)
            else ToolResult(
                ok=False,
                stderr="Input request was skipped because another input request was invalid",
            )
            for item in prepared
        )
        _append_tool_results(pending_messages, run, calls, rejected_results)
        return ()

    dependencies: list[Dependency] = []
    results: list[ToolResult] = []
    for item in prepared:
        assert not isinstance(item, ToolResult)
        dependency, handle = item
        run.add_dependency(dependency)
        dependencies.append(dependency)
        if handle is not None:
            run.add_secret_handle(dependency, handle)
        waiting_for = "a Secret" if handle is not None else "user input"
        results.append(ToolResult(ok=True, stdout=f"Waiting for {waiting_for}."))
    _append_tool_results(pending_messages, run, calls, tuple(results))
    run.transition(RunStatus.WAITING)
    return tuple(dependencies)


async def _run_turns(
    session: Session,
    run: Run,
    model: ModelAdapter,
    registry: ToolRegistry,
    secret_command_runner: SecretCommandRunner | None,
    emit: EmitCallback,
    store: RunStore,
    context_manager: AgentContextManager,
    agent_spec: AgentSpec,
    delegation: DelegationRuntime | None = None,
    scheduler: CooperativeScheduler | None = None,
) -> Run:
    scheduler = scheduler or (delegation.scheduler if delegation else CooperativeScheduler())
    model = scheduler.model(model)
    if secret_command_runner is not None:
        notice = reissue_lost_secret_dependencies(run, secret_command_runner)
        if notice is not None:
            _checkpoint(session, run, store, context_manager, [notice])
            emit("A process-local Secret was lost and must be entered again.")
            return run
    worktrees = delegation.worktrees if delegation is not None else WorktreeManager()
    tree = bound_worktree(session, run, store)
    if tree is not None:
        await run_blocking(lambda: worktrees.validate(tree))
    workspace = run.workspace(session, tree)
    definitions = tuple(
        definition
        for definition in (*runtime_tool_definitions(), *registry.definitions())
        if _tool_allowed(run, definition.name, agent_spec.allowed_tools)
        and (delegation is not None or definition.name != DELEGATE_TOOL.name)
        and (run.parent_run_id is None or (
            definition.name != DELEGATE_TOOL.name
            and definition.name not in WORKTREE_TOOL_NAMES
        ))
        and (delegation is not None or definition.name not in WORKTREE_TOOL_NAMES)
    )
    available_tools = {definition.name for definition in definitions}
    retried_output = False
    while True:
        if run.max_steps and run.model_turns >= run.max_steps:
            run.transition(RunStatus.PAUSED)
            _checkpoint(session, run, store, context_manager, [])
            emit(f"Model turn limit reached ({run.max_steps})")
            return run
        pending_messages: list[ModelMessage] = []
        messages_after_checkpoint: list[str] = []
        details_after_checkpoint: list[str] = []
        tool_outcomes: list[tuple[str, bool]] = []
        return_after_checkpoint = False
        try:
            limit = f"/{run.max_steps}" if run.max_steps else ""
            emit_detail(emit, f"Model turn {run.model_turns + 1}{limit}")
            context = await _prepare_model_context(
                session, run, model, definitions, agent_spec.instructions, store,
                context_manager, workspace, emit,
            )
            turn = await model.complete(context, definitions)
            run.model_turns += 1
            if turn.stop_reason == "max_tokens":
                context_manager.record_usage(
                    store.load_context_scope(run.context_scope_id), context, definitions, turn
                )
                pending_messages.append(ModelMessage("user", ({
                    "type": "text",
                    "text": (
                        "[Keyline runtime] Your last response was truncated. Its tool calls "
                        "were discarded. Reply more briefly or split tool calls across turns."
                    ),
                },), run.run_id))
                if retried_output:
                    run.error = "Model output truncated after retry"
                    run.transition(RunStatus.PAUSED)
                _checkpoint(session, run, store, context_manager, pending_messages)
                emit(f"Model output truncated (usage={turn.usage})")
                if retried_output:
                    emit(f"{run.error}. Use resume to try again.")
                    return run
                retried_output = True
                continue
            retried_output = False
            if not turn.content:
                raise ModelProtocolError("Model returned an empty turn")
            _validate_turn_tool_calls(turn.content, turn.tool_calls)
            context_manager.record_usage(
                store.load_context_scope(run.context_scope_id), context, definitions, turn
            )
            pending_messages.append(
                ModelMessage(role="assistant", content=turn.content, run_id=run.run_id)
            )

            if turn.tool_calls:
                if turn.text:
                    emit_detail(emit, f"Model: {turn.text}", summary=turn.text)
                dependency_calls = tuple(
                    call
                    for call in turn.tool_calls
                    if call.name in {ASK_USER_TOOL.name, REQUEST_SECRET_TOOL.name}
                )
                delegate_calls = tuple(
                    call for call in turn.tool_calls if call.name == DELEGATE_TOOL.name
                )
                unavailable = {call.name for call in turn.tool_calls} - available_tools
                if unavailable:
                    error = ToolResult(
                        ok=False,
                        stderr=(
                            f"Unavailable tools: {', '.join(sorted(unavailable))}. "
                            "No tools in this turn were executed. Use only allowed tools "
                            "provided in this request."
                        ),
                    )
                    _append_tool_results(
                        pending_messages, run, turn.tool_calls,
                        tuple(error for _call in turn.tool_calls),
                    )
                    messages_after_checkpoint.append("Rejected unavailable tool calls")
                elif delegate_calls and len(delegate_calls) != len(turn.tool_calls):
                    _append_tool_results(
                        pending_messages,
                        run,
                        turn.tool_calls,
                        tuple(
                            ToolResult(
                                ok=False,
                                stderr="A delegation turn may contain only delegate calls",
                            )
                            for _call in turn.tool_calls
                        ),
                    )
                    messages_after_checkpoint.append("Rejected mixed delegation turn")
                elif delegate_calls:
                    prepared = (
                        delegation.prepare_batch(delegate_calls)
                        if delegation is not None
                        else ToolResult(ok=False, stderr="Delegation is unavailable")
                    )
                    if isinstance(prepared, ToolResult):
                        _append_tool_results(
                            pending_messages,
                            run,
                            delegate_calls,
                            tuple(prepared for _call in delegate_calls),
                        )
                        messages_after_checkpoint.append("Delegation batch rejected")
                    else:
                        assert delegation is not None
                        run.transition(RunStatus.WAITING)
                        _checkpoint(session, run, store, context_manager, pending_messages)
                        children = await delegation.run_batch(
                            session,
                            run,
                            delegate_calls,
                            prepared,
                            registry,
                            secret_command_runner,
                            emit,
                            store,
                        )
                        if delegation.scheduler.ready_to_join(children):
                            await delegation.append_results(pending_messages, run, children, store)
                            run.transition(RunStatus.RUNNING)
                            messages_after_checkpoint.append(
                                f"Joined {len(children)} child runs"
                            )
                        else:
                            messages_after_checkpoint.append(
                                "Delegation batch is waiting for child input"
                            )
                            return_after_checkpoint = True
                elif dependency_calls and len(dependency_calls) != len(turn.tool_calls):
                    dependency_error = ToolResult(
                        ok=False,
                        stderr=(
                            "Submit ask_user and request_secret calls in a turn of their own, "
                            "separate from other tools"
                        ),
                    )
                    _append_tool_results(
                        pending_messages,
                        run,
                        turn.tool_calls,
                        tuple(dependency_error for _call in turn.tool_calls),
                    )
                    messages_after_checkpoint.append(
                        "Rejected tool turn: input requests cannot be mixed with other tools"
                    )
                elif dependency_calls:
                    dependencies = _create_wait_dependencies(
                        run, dependency_calls, pending_messages
                    )
                    if not dependencies:
                        messages_after_checkpoint.append("Input requests could not be sent")
                    else:
                        details_after_checkpoint.extend(
                            (
                                "Waiting for text: "
                                if dependency.kind is DependencyKind.TEXT
                                else "Waiting for Secret input: "
                            )
                            + dependency.prompt
                            for dependency in dependencies
                        )
                        return_after_checkpoint = True
                else:
                    _checkpoint(session, run, store, context_manager, pending_messages)
                    results = await _execute_tool_calls(
                        session,
                        run,
                        turn.tool_calls,
                        registry,
                        secret_command_runner,
                        emit,
                        store,
                        pending_messages,
                        scheduler,
                        worktrees,
                        agent_spec.allowed_tools,
                    )
                    _append_tool_results(pending_messages, run, turn.tool_calls, results)
                    for call, result in zip(turn.tool_calls, results, strict=True):
                        if call.name == PLAN_TOOL.name:
                            if result.ok:
                                messages_after_checkpoint.append(
                                    "Plan updated: " + " | ".join(
                                        f"[{step.status}] {step.text}" for step in run.plan
                                    ) if run.plan else "Plan cleared"
                                )
                            else:
                                messages_after_checkpoint.append(
                                    f"Plan update failed: {result.stderr}"
                                )
                        else:
                            tool_outcomes.append((call.name, result.ok))
            elif turn.stop_reason == "end_turn" and turn.text:
                run.final_summary = turn.text
                run.transition(RunStatus.COMPLETED)
                return_after_checkpoint = True
            else:
                raise ModelProtocolError(
                    "Model stopped without tool calls or a non-empty final end_turn response"
                )
        except (CompactionPaused, ModelTimeoutError) as exc:
            run.error = str(exc)
            run.transition(RunStatus.PAUSED)
            _checkpoint(session, run, store, context_manager, pending_messages)
            emit(f"{run.error}. Use resume to try again.")
            return run
        except StorageError:
            raise
        except UserCancelledError as exc:
            _terminate_run(run, RunStatus.CANCELLED, str(exc))
            _checkpoint(session, run, store, context_manager, pending_messages)
            raise
        except (KeylineError, ContextPressureError) as exc:
            _terminate_run(run, RunStatus.FAILED, str(exc))
            _checkpoint(session, run, store, context_manager, pending_messages)
            raise
        except Exception as exc:
            unexpected_error = f"Unexpected runtime failure ({type(exc).__name__})"
            _terminate_run(run, RunStatus.FAILED, unexpected_error)
            _checkpoint(session, run, store, context_manager, pending_messages)
            raise AgentLoopError(unexpected_error) from None

        _checkpoint(session, run, store, context_manager, pending_messages)
        for message in messages_after_checkpoint:
            emit(message)
        emit_tool_results(emit, tool_outcomes)
        for message in details_after_checkpoint:
            emit_detail(emit, message)
        if run.status is RunStatus.COMPLETED:
            emit_detail(
                emit, "Run completed", summary="Completed" if run.parent_run_id else None,
            )
        if return_after_checkpoint:
            return run


def _terminate_run(run: Run, status: RunStatus, error: str) -> None:
    run.error = error
    if run.status in {RunStatus.RUNNING, RunStatus.WAITING}:
        run.transition(status)


def initialize_run(
    session: Session, run: Run, request: str, *, store: RunStore, agent_spec: AgentSpec,
) -> None:
    """Persist a runnable Run and its original request in one transaction."""
    if not request.strip():
        raise AgentLoopError("Run request must not be empty")
    if run.max_steps < 0:
        raise ValueError("max_steps must be >= 0")
    if run.status is not RunStatus.CREATED:
        raise AgentLoopError("Only a newly created run can be started")
    if run.session_id != session.session_id:
        raise AgentLoopError(f"Run {run.run_id} does not belong to the session")
    if store.has_run_messages(run.run_id):
        raise AgentLoopError(f"Run {run.run_id} already has model messages")
    run.model_name = model_name_for_run(run, agent_spec)
    session.workspace = session.workspace.resolve()
    run.transition(RunStatus.RUNNING)
    prompt = ModelMessage("user", ({"type": "text", "text": request},), run.run_id)
    messages = [prompt]
    if run.previous_run_id is not None:
        messages.append(ModelMessage("user", ({
            "type": "text",
            "text": "[Keyline runtime] The preceding request starts a new task with no plan.",
        },), run.run_id))
    store.create_run(session, run, tuple(messages))


async def start_run(
    session: Session,
    run: Run,
    model: ModelAdapter,
    registry: ToolRegistry,
    *,
    request: str,
    emit: EmitCallback | None = None,
    store: RunStore,
    secret_command_runner: SecretCommandRunner | None = None,
    context_manager: AgentContextManager | None = None,
    agent_spec: AgentSpec,
    delegation: DelegationRuntime | None = None,
    scheduler: CooperativeScheduler | None = None,
) -> Run:
    """Start one user-request run and execute until terminal state or a wait."""
    scheduler = scheduler or (delegation.scheduler if delegation else CooperativeScheduler())
    with scheduler.run_scope(run):
        output = emit or (lambda _message: None)
        model = scheduler.model(model)
        current_context_manager = context_manager or AgentContextManager(
            policy=agent_spec.default_budget,
            scope_id=run.context_scope_id,
        )
        current_context_manager.bind_scope(run.context_scope_id)
        initialize_run(session, run, request, store=store, agent_spec=agent_spec)
        _sync_context(run, store, current_context_manager)
        emit_detail(output, f"Run started: {run.run_id}")
        return await _run_turns(
            session,
            run,
            model,
            registry,
            secret_command_runner,
            output,
            store,
            current_context_manager,
            agent_spec,
            delegation,
            scheduler,
        )


def _run_tail_message(run: Run, store: RunStore) -> ModelMessage | None:
    count = store.message_count(run.context_scope_id)
    if not count:
        return None
    tail = next(store.read_messages(run.context_scope_id, count - 1, count), None)
    return tail.message if tail is not None and tail.message.run_id == run.run_id else None


def prepare_run_for_resume(
    session: Session,
    run: Run,
    secret_command_runner: SecretCommandRunner,
    *,
    store: RunStore,
) -> bool:
    """Recover process-local Secret state and persist it before CLI presentation."""
    if run.session_id != session.session_id:
        raise AgentLoopError(f"Run {run.run_id} does not belong to the session")
    tail = _run_tail_message(run, store)
    if tail is not None and tail.role == "assistant":
        # Recovery owns prerequisites for an unfinished tool turn, even before a ToolRun exists.
        return False
    notice = reissue_lost_secret_dependencies(run, secret_command_runner)
    if notice is None:
        return False
    store.checkpoint_run(session, run, (notice,))
    return True


async def continue_run(
    session: Session,
    run: Run,
    model: ModelAdapter,
    registry: ToolRegistry,
    *,
    emit: EmitCallback | None = None,
    store: RunStore,
    pending_messages: tuple[ModelMessage, ...],
    secret_command_runner: SecretCommandRunner | None = None,
    context_manager: AgentContextManager | None = None,
    agent_spec: AgentSpec,
    delegation: DelegationRuntime | None = None,
    scheduler: CooperativeScheduler | None = None,
) -> Run:
    """Persist a resolved dependency, then continue its durable run."""
    scheduler = scheduler or (delegation.scheduler if delegation else CooperativeScheduler())
    with scheduler.run_scope(run):
        if run.status not in {RunStatus.RUNNING, RunStatus.WAITING}:
            raise AgentLoopError("Only a run resolving dependencies can continue")
        if run.status is RunStatus.RUNNING and run.open_dependencies():
            raise AgentLoopError("Run cannot resume while dependencies remain open")
        if run.status is RunStatus.WAITING and not run.open_dependencies():
            raise AgentLoopError("Waiting run has no open dependencies")
        if run.session_id != session.session_id:
            raise AgentLoopError(f"Run {run.run_id} does not belong to the session")
        if not store.has_run_messages(run.run_id):
            raise AgentLoopError("A resumed run must have model protocol history")
        run.model_name = model_name_for_run(run, agent_spec)
        output = emit or (lambda _message: None)
        model = scheduler.model(model)
        current_context_manager = context_manager or AgentContextManager(
            policy=agent_spec.default_budget,
            scope_id=run.context_scope_id,
        )
        current_context_manager.bind_scope(run.context_scope_id)
        _sync_context(run, store, current_context_manager)
        tail = _run_tail_message(run, store)
        recovering_tools = tail is not None and tail.role == "assistant"
        # A Secret re-entry only changes runtime state. The next protocol message must
        # contain the results for the assistant's outstanding tool calls.
        pending = [] if recovering_tools else list(pending_messages)
        _checkpoint(session, run, store, current_context_manager, pending)
        if run.status is RunStatus.WAITING:
            output(f"Input received; {len(run.open_dependencies())} dependencies remain")
            return run
        emit_detail(output, "Input received; resuming run")
        if recovering_tools:
            from keyline_agent.runtime.recovery import resume_run

            return await resume_run(
                session, run, model, registry, store=store, agent_spec=agent_spec,
                emit=output, secret_command_runner=secret_command_runner,
                context_manager=current_context_manager, delegation=delegation, scheduler=scheduler,
            )
        return await _run_turns(
            session,
            run,
            model,
            registry,
            secret_command_runner,
            output,
            store,
            current_context_manager,
            agent_spec,
            delegation,
            scheduler,
        )
