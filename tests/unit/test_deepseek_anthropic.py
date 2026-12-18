import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import anthropic
import httpx
import pytest
from anthropic.types import Message

from keyline_agent.inputs import EphemeralSecretStore
from keyline_agent.memory.workspace import append_memory, read_memory
from keyline_agent.models.base import ToolDefinition
from keyline_agent.models.deepseek_anthropic import (
    DEEPSEEK_MAX_OUTPUT_TOKENS,
    DeepSeekAnthropicModel,
)
from keyline_agent.models.errors import ModelProtocolError, ModelProviderError
from keyline_agent.models.protocol import ModelContext, ModelMessage, ModelUsage
from keyline_agent.runtime.dependencies import resolve_text_dependency
from keyline_agent.runtime.loop import continue_run, start_run
from keyline_agent.runtime.recovery import resume_paused_run, resume_run
from keyline_agent.runtime.runs import create_followup_run
from keyline_agent.runtime.secret_dependencies import resolve_secret_dependency
from keyline_agent.runtime.state import Run, RunStatus, Session
from keyline_agent.storage.sqlite import SQLiteStateStore
from keyline_agent.tools import create_default_registry
from keyline_agent.tools.secret_command import SecretCommandRunner
from tests.history_support import TEST_AGENT_SPEC, fresh_store, history, run_async


class FakeMessages:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.requests: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient:
    def __init__(self, responses: list[Any]) -> None:
        self.messages = FakeMessages(responses)


@run_async
async def test_normalizes_thinking_text_and_tool_use() -> None:
    client = FakeClient(
        [
            {
                "content": [
                    {"type": "thinking", "thinking": "inspect first", "signature": "sig"},
                    {"type": "text", "text": "Checking."},
                    {
                        "type": "tool_use",
                        "id": "call-1",
                        "name": "read_file",
                        "input": {"path": "x.py"},
                    },
                ],
                "stop_reason": "tool_use",
            }
        ]
    )
    model = DeepSeekAnthropicModel(api_key="canary", client=client)
    context = ModelContext(
        system_prompt="system",
        messages=(
            ModelMessage(
                "user",
                ({"type": "text", "text": "goal"},),
                run_id="internal-run-id",
            ),
        ),
    )
    definition = ToolDefinition("read_file", "read", {"type": "object"})

    turn = await model.complete(context, (definition,))

    assert turn.text == "Checking."
    assert turn.tool_calls[0].arguments == {"path": "x.py"}
    assert turn.content[0]["signature"] == "sig"
    request = client.messages.requests[0]
    assert request["model"] == "deepseek-v4-flash"
    assert request["max_tokens"] == 16_384
    assert request["system"] == "system"
    assert request["tools"][0]["name"] == "read_file"
    assert "run_id" not in request["messages"][0]


@run_async
async def test_request_output_budget_overrides_default_up_to_provider_limit() -> None:
    reply = {"stop_reason": "end_turn", "content": [{"type": "text", "text": "Done"}]}
    client = FakeClient([reply, reply, reply])
    model = DeepSeekAnthropicModel(api_key="canary", client=client, max_tokens=512)
    context = ModelContext("system", ())
    for override in (None, 32_768, DEEPSEEK_MAX_OUTPUT_TOKENS + 1):
        await model.complete(replace(context, max_tokens=override), ())
    assert model.max_tokens == 512
    assert [request["max_tokens"] for request in client.messages.requests] == [
        512, 32_768, DEEPSEEK_MAX_OUTPUT_TOKENS,
    ]


@pytest.mark.parametrize("with_tools", [False, True])
@run_async
async def test_truncated_turn_is_retried_without_storing_output_or_running_tools(
    tmp_path: Path, with_tools: bool,
) -> None:
    content = [{"type": "text", "text": "Partial reply"}]
    if with_tools:
        content.extend([
            {
                "type": "tool_use", "id": "discard", "name": "write_file",
                "input": {"path": "unwanted.txt", "content": "Do not write this"},
            },
            {"type": "tool_use", "id": "incomplete", "name": "write_file"},
        ])
    client = FakeClient([
        {
            "stop_reason": "max_tokens", "content": content,
            "usage": {
                "input_tokens": 70, "output_tokens": 512, "cache_read_input_tokens": 30,
            },
        },
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": "Done"}]},
    ])
    session = Session(workspace=tmp_path)
    store = fresh_store(tmp_path, session)
    run = Run(session_id=session.session_id, agent_spec_id=TEST_AGENT_SPEC.spec_id)
    diagnostics: list[str] = []
    await start_run(
        session, run, DeepSeekAnthropicModel(api_key="canary", client=client, max_tokens=512),
        create_default_registry(lambda _cwd, _argv: True),
        request="Inspect", store=store, agent_spec=TEST_AGENT_SPEC, emit=diagnostics.append,
    )

    assert store.load_run(run.run_id).status is RunStatus.COMPLETED
    assert store.load_run(run.run_id).model_turns == 2
    assert not (tmp_path / "unwanted.txt").exists()
    goal, guidance, final = history(store, session)
    assert [message.role for message in (goal, guidance, final)] == ["user", "user", "assistant"]
    assert "tool calls were discarded" in guidance.content[0]["text"]
    assert final.content == ({"type": "text", "text": "Done"},)
    before, retry = client.messages.requests
    assert retry["messages"][:-1] == before["messages"]
    assert {k: v for k, v in retry.items() if k != "messages"} == {
        k: v for k, v in before.items() if k != "messages"
    }
    assert any(
        "output_tokens=512" in line and "cache_read_tokens=30" in line for line in diagnostics
    )
    checkpoint = store.load_context_checkpoint(run.context_scope_id)
    assert checkpoint is not None and checkpoint.token_measurement is not None
    assert checkpoint.token_measurement.tokens == 100
    assert checkpoint.token_measurement.message_count == 1


@run_async
async def test_loop_round_trips_thinking_and_tool_result(tmp_path: Path) -> None:
    (tmp_path / "x.py").write_text("value = 1\n", encoding="utf-8")
    client = FakeClient(
        [
            {
                "content": [
                    {"type": "thinking", "thinking": "read it", "signature": "signed"},
                    {
                        "type": "tool_use",
                        "id": "call-1",
                        "name": "read_file",
                        "input": {"path": "x.py"},
                    },
                ],
                "stop_reason": "tool_use",
            },
            {
                "content": [{"type": "text", "text": "Inspected x.py."}],
                "stop_reason": "end_turn",
            },
        ]
    )
    session = Session(workspace=tmp_path)
    run = Run(session_id=session.session_id, agent_spec_id="test")

    await start_run(
        session,
        run,
        DeepSeekAnthropicModel(api_key="canary", client=client),
        create_default_registry(lambda _cwd, _argv: True),
        request="inspect",
        store=fresh_store(tmp_path, session),
        agent_spec=TEST_AGENT_SPEC,
    )

    assert run.status is RunStatus.COMPLETED
    second_messages = client.messages.requests[1]["messages"]
    first_request, second_request = client.messages.requests
    assert first_request["system"] == second_request["system"]
    assert first_request["tools"] == second_request["tools"]
    assert second_messages[:len(first_request["messages"])] == first_request["messages"]
    assert second_messages[-2]["content"][0]["type"] == "thinking"
    assert second_messages[-2]["content"][0]["signature"] == "signed"
    assert second_messages[-1]["content"][0]["tool_use_id"] == "call-1"


@pytest.mark.parametrize("timeout_count", [1, 2])
@run_async
async def test_timeout_retry_or_pause_and_resume_without_replaying_tools(
    tmp_path: Path, timeout_count: int,
) -> None:
    timeout = anthropic.APITimeoutError(httpx.Request("POST", "https://example.test"))
    client = FakeClient([
        {"stop_reason": "tool_use", "content": [{
            "type": "tool_use", "id": "write", "name": "write_file",
            "input": {"path": "created.txt", "content": "new"},
        }]},
        *([timeout] * timeout_count),
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": "Done"}]},
    ])
    model = DeepSeekAnthropicModel(api_key="canary", client=client)
    session = Session(workspace=tmp_path)
    store = fresh_store(tmp_path, session)
    run = Run(session_id=session.session_id, agent_spec_id=TEST_AGENT_SPEC.spec_id)
    registry = create_default_registry(lambda _cwd, _argv: True)
    await start_run(
        session, run, model, registry, request="Write once", store=store,
        agent_spec=TEST_AGENT_SPEC,
    )

    restored = store.load_run(run.run_id)
    if timeout_count == 2:
        assert restored.status is RunStatus.PAUSED
        assert restored.error == "DeepSeek request timed out"
        assert restored.model_turns == 1
        assert len(client.messages.requests) == 3
        original = history(store, session)
        resume_paused_run(session, restored, store=store)
        (tmp_path / "created.txt").write_text("changed between requests")
        await resume_run(
            session, restored, model, registry, store=store, agent_spec=TEST_AGENT_SPEC,
        )
        assert history(store, session)[:-1] == original
        assert (tmp_path / "created.txt").read_text() == "changed between requests"

    completed = store.load_run(run.run_id)
    assert completed.status is RunStatus.COMPLETED and completed.error is None
    assert completed.model_turns == 2
    assert [tool.tool_call_id for tool in completed.tool_runs] == ["write"]
    assert len(client.messages.requests) == timeout_count + 2
    assert client.messages.requests[1] == client.messages.requests[2]


@run_async
async def test_request_prefix_survives_plan_memory_wait_and_followup(tmp_path: Path) -> None:
    def calls(*values: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
        return {"stop_reason": "tool_use", "content": [
            {"type": "tool_use", "id": call_id, "name": name, "input": args}
            for call_id, name, args in values
        ]}

    done = {"stop_reason": "end_turn", "content": [{"type": "text", "text": "Done."}]}
    client = FakeClient([
        calls(("plan", "update_plan", {"steps": [{"text": "Inspect", "status": "pending"}]})),
        calls(("clear", "update_plan", {"steps": []})),
        calls(("memory", "append_memory", {"content": "Updated convention"})),
        calls(
            ("ask", "ask_user", {"prompt": "Which version?"}),
            ("secret", "request_secret", {
                "prompt": "Enter the key", "purpose": "integration test",
                "environment_variable": "TEST_API_KEY",
            }),
        ),
        done,
        done,
    ])
    model = DeepSeekAnthropicModel(api_key="offline", client=client)
    append_memory(tmp_path, "Pinned convention")
    session = Session(tmp_path)
    store = fresh_store(tmp_path, session)
    registry = create_default_registry(lambda *_: True, memory_workspace=tmp_path)
    agent = replace(
        TEST_AGENT_SPEC, allowed_tools=TEST_AGENT_SPEC.allowed_tools | {"append_memory"},
    )
    run = Run(session.session_id, agent.spec_id)
    await start_run(
        session, run, model, registry, request="Investigate", store=store, agent_spec=agent,
    )
    assert run.status is RunStatus.WAITING and run.plan == []
    assert "Updated convention" in read_memory(tmp_path)

    store = SQLiteStateStore(store.database_path)
    session = store.load_session(session.session_id)
    run = store.load_run(run.run_id)
    text, secret = run.open_dependencies()
    secrets = EphemeralSecretStore()
    runner = SecretCommandRunner(secrets.consumer(), lambda *_: True)
    answer = resolve_text_dependency(session, run, text.dependency_id, "Python 3.11")
    await continue_run(session, run, model, registry, store=store, agent_spec=agent,
                       pending_messages=(answer,), secret_command_runner=runner)
    assert run.status is RunStatus.WAITING and len(client.messages.requests) == 4
    canary = "raw-secret-never-visible"
    receipt = resolve_secret_dependency(
        session, run, secret.dependency_id, canary, secrets.writer(),
    )
    await continue_run(session, run, model, registry, store=store, agent_spec=agent,
                       pending_messages=(receipt,), secret_command_runner=runner)
    assert run.status is RunStatus.COMPLETED
    followup = create_followup_run(session, [run])
    await start_run(session, followup, model, registry, request="Next task", store=store,
                    agent_spec=agent)

    requests = client.messages.requests
    for previous, current in zip(requests, requests[1:], strict=False):
        assert current["system"] == previous["system"]
        assert current["tools"] == previous["tools"]
        assert current["messages"][:len(previous["messages"])] == previous["messages"]
    payload = json.dumps(requests)
    for private in (run.run_id, followup.run_id, text.dependency_id, secret.dependency_id, canary):
        assert private not in payload
    paired, text_answer, secret_answer = requests[-2]["messages"][-3:]
    assert [block["tool_use_id"] for block in paired["content"]] == ["ask", "secret"]
    assert "Python 3.11" in text_answer["content"][0]["text"]
    assert run.secret_handles[0].secret_handle in secret_answer["content"][0]["text"]
    assert "starts a new task" in requests[-1]["messages"][-1]["content"][0]["text"]


@run_async
async def test_adapter_sends_consecutive_user_messages_without_domain_normalization() -> None:
    client = FakeClient(
        [
            {
                "content": [{"type": "text", "text": "continued"}],
                "stop_reason": "end_turn",
            }
        ]
    )
    model = DeepSeekAnthropicModel(api_key="canary", client=client)
    context = ModelContext(
        system_prompt="system",
        messages=(
            ModelMessage(
                "user",
                (
                    {
                        "type": "tool_result",
                        "tool_use_id": "ask-1",
                        "content": "dependency registered",
                    },
                ),
                run_id="run",
            ),
            ModelMessage(
                "user",
                ({"type": "text", "text": "User response: navy"},),
                run_id="run",
            ),
        ),
    )

    await model.complete(context, ())

    messages = client.messages.requests[0]["messages"]
    assert [message["role"] for message in messages] == ["user", "user"]
    assert messages[0]["content"][0]["tool_use_id"] == "ask-1"
    assert messages[1]["content"][0]["text"] == "User response: navy"
    assert all("run_id" not in message for message in messages)


@run_async
async def test_provider_error_does_not_leak_api_key() -> None:
    secret = "canary-super-secret"
    client = FakeClient([RuntimeError(secret)])
    model = DeepSeekAnthropicModel(api_key=secret, client=client)
    context = ModelContext("system", ())

    with pytest.raises(ModelProviderError) as raised:
        await model.complete(context, ())

    assert secret not in str(raised.value)
    assert secret not in repr(model)
    assert secret not in vars(model)


@pytest.mark.parametrize("sdk_response", [False, True])
@run_async
async def test_usage_is_normalized_from_mapping_and_sdk_message(sdk_response: bool) -> None:
    payload: dict[str, Any] = {
        "id": "msg-1", "type": "message", "role": "assistant", "model": "test",
        "content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 100, "output_tokens": 20,
                  "cache_creation_input_tokens": 30, "cache_read_input_tokens": 40},
    }
    response = Message.model_validate(payload) if sdk_response else payload
    model = DeepSeekAnthropicModel(api_key="canary", client=FakeClient([response]))
    turn = await model.complete(ModelContext("system", ()), ())
    assert turn.usage == ModelUsage(
        input_tokens=100, output_tokens=20, cache_write_tokens=30, cache_read_tokens=40,
    )
    assert turn.usage.total_input_tokens == 170


@pytest.mark.parametrize("usage", [
    {}, {"input_tokens": 1}, {"input_tokens": -1, "output_tokens": 2},
    {"input_tokens": True, "output_tokens": 2},
    {"input_tokens": 1.5, "output_tokens": 2},
    {"input_tokens": 1, "output_tokens": 2, "cache_read_input_tokens": False},
    {"input_tokens": 1, "output_tokens": 2, "cache_read_input_tokens": "100"},
])
@run_async
async def test_invalid_usage_is_rejected(usage: dict[str, Any]) -> None:
    model = DeepSeekAnthropicModel(api_key="canary", client=FakeClient([{
        "content": [{"type": "text", "text": "done"}], "usage": usage,
    }]))
    with pytest.raises(ModelProtocolError, match="token usage"):
        await model.complete(ModelContext("system", ()), ())
