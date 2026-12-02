import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest

from data.gateway.openai_gateway import LLMAuthenticationError, LLMUnavailableError, OpenAIGateway
from data.model.agent_model import ToolCall, ToolDefinition, ToolResult, ToolRound
from data.model.chat_model import ChatMessage

MESSAGES = [
    ChatMessage(role="user", content="Olá"),
    ChatMessage(role="assistant", content="Olá! Em que posso ajudar?"),
    ChatMessage(role="user", content="Prefiro respostas curtas."),
]
TOOL = ToolDefinition(name="save_memory", description="Guarda.", parameters={"type": "object"})


@pytest.fixture
def mock_connect(monkeypatch):
    connection = MagicMock()
    connection.ollama_url.return_value = None
    monkeypatch.setattr("data.gateway.openai_gateway.OpenAIConnect", connection)
    return connection


def _completion(content: str | None = None, tool_calls: list | None = None) -> MagicMock:
    message = MagicMock(content=content, tool_calls=tool_calls)
    return MagicMock(choices=[MagicMock(message=message)])


def _function_call(call_id: str, name: str, arguments: str) -> MagicMock:
    call = MagicMock(id=call_id, type="function")
    call.function.name = name
    call.function.arguments = arguments
    return call


def _client(**create_kwargs) -> MagicMock:
    client = MagicMock()
    client.chat.completions.create = AsyncMock(**create_kwargs)
    return client


def _status_error(error_class, status: int, body: dict | None = None):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return error_class(f"Error code: {status}", response=httpx.Response(status, request=request), body=body)


@pytest.mark.asyncio
async def test_generate_turn_sends_instructions_and_history_and_returns_text(mock_connect):
    client = _client(return_value=_completion(content="Combinado."))
    mock_connect.get_client.return_value = client

    turn = await OpenAIGateway.generate_turn(MESSAGES, "instruções de teste")

    assert turn.text == "Combinado."
    assert turn.tool_calls == []
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["messages"] == [
        {"role": "system", "content": "instruções de teste"},
        {"role": "user", "content": "Olá"},
        {"role": "assistant", "content": "Olá! Em que posso ajudar?"},
        {"role": "user", "content": "Prefiro respostas curtas."},
    ]
    assert kwargs["store"] is False
    assert "tools" not in kwargs


@pytest.mark.asyncio
async def test_generate_turn_returns_function_calls_and_ignores_other_tool_types(mock_connect):
    custom_call = MagicMock(type="custom")
    client = _client(return_value=_completion(tool_calls=[
        _function_call("call_1", "save_memory", '{"content": "Prefere respostas curtas."}'),
        custom_call,
    ]))
    mock_connect.get_client.return_value = client

    turn = await OpenAIGateway.generate_turn(MESSAGES, "instruções", tools=[TOOL])

    assert turn.text == ""
    assert turn.tool_calls == [ToolCall("call_1", "save_memory", '{"content": "Prefere respostas curtas."}')]
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["tools"][0]["function"]["name"] == "save_memory"
    assert kwargs["tool_choice"] == "auto"


@pytest.mark.asyncio
async def test_generate_turn_sends_previous_tool_rounds_and_can_disable_tools(mock_connect):
    client = _client(return_value=_completion(content="Feito."))
    mock_connect.get_client.return_value = client
    tool_round = ToolRound(
        calls=[ToolCall("call_1", "save_memory", '{"content": "x"}')],
        results=[ToolResult("call_1", "Memória guardada com o número 1.")],
    )

    await OpenAIGateway.generate_turn(MESSAGES, "instruções", [TOOL], [tool_round], allow_tools=False)

    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["messages"][-2] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "save_memory", "arguments": '{"content": "x"}'}}
        ],
    }
    assert kwargs["messages"][-1] == {
        "role": "tool", "tool_call_id": "call_1", "content": "Memória guardada com o número 1.",
    }
    assert kwargs["tool_choice"] == "none"


@pytest.mark.asyncio
async def test_generate_turn_raises_llm_unavailable_when_sdk_fails(mock_connect):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_connect.get_client.return_value = _client(side_effect=openai.APIConnectionError(request=request))

    with pytest.raises(LLMUnavailableError):
        await OpenAIGateway.generate_turn(MESSAGES, "instruções")


@pytest.mark.asyncio
async def test_generate_turn_error_reason_carries_status_and_openai_message(mock_connect):
    error = _status_error(openai.NotFoundError, 404, {"message": "The model `o4-mini` does not exist."})
    mock_connect.get_client.return_value = _client(side_effect=error)

    with pytest.raises(LLMUnavailableError) as raised:
        await OpenAIGateway.generate_turn(MESSAGES, "instruções")

    assert raised.value.reason == "HTTP 404: The model `o4-mini` does not exist."


@pytest.mark.asyncio
async def test_generate_turn_raises_authentication_error_when_key_is_rejected(mock_connect):
    mock_connect.get_client.return_value = _client(side_effect=_status_error(openai.AuthenticationError, 401))

    with pytest.raises(LLMAuthenticationError):
        await OpenAIGateway.generate_turn(MESSAGES, "instruções")


def _async_models(*model_ids: str):
    async def iterate():
        for model_id in model_ids:
            yield MagicMock(id=model_id)

    return iterate()


@pytest.mark.asyncio
async def test_list_model_ids_returns_ids_from_account(mock_connect):
    client = MagicMock()
    client.models.list = MagicMock(return_value=_async_models("gpt-4o", "whisper-1"))
    mock_connect.get_client.return_value = client

    assert await OpenAIGateway.list_model_ids() == ["gpt-4o", "whisper-1"]


@pytest.mark.asyncio
async def test_list_model_ids_raises_authentication_error_when_key_is_rejected(mock_connect):
    client = MagicMock()
    client.models.list = MagicMock(side_effect=_status_error(openai.AuthenticationError, 401))
    mock_connect.get_client.return_value = client

    with pytest.raises(LLMAuthenticationError):
        await OpenAIGateway.list_model_ids()


def _chunk(content=None, reasoning=None, tool_calls=None):
    delta = MagicMock(content=content, tool_calls=tool_calls, model_extra={"reasoning": reasoning} if reasoning else {})
    delta.reasoning = reasoning
    return MagicMock(choices=[MagicMock(delta=delta)])


def _tool_part(index, call_id=None, name=None, arguments=None):
    part = MagicMock(index=index, id=call_id)
    part.function.name = name
    part.function.arguments = arguments
    return part


class _Stream:
    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for chunk in self._chunks:
            yield chunk


@pytest.mark.asyncio
async def test_streamed_turn_reports_reasoning_text_and_joins_tool_call_parts(mock_connect):
    client = _client(return_value=_Stream([
        _chunk(reasoning="Quer um filme. "),
        _chunk(reasoning="Vou procurar."),
        _chunk(tool_calls=[_tool_part(0, "call_1", "search_movie", '{"title": ')]),
        _chunk(tool_calls=[_tool_part(0, None, None, '"Interestelar"}')]),
        _chunk(content="Vou ver."),
    ]))
    mock_connect.get_client.return_value = client
    seen = []

    turn = await OpenAIGateway.generate_turn(MESSAGES, "instruções", [TOOL], on_stream=lambda *event: seen.append(event))

    assert turn.reasoning == "Quer um filme. Vou procurar."
    assert turn.text == "Vou ver."
    assert turn.tool_calls == [ToolCall(id="call_1", name="search_movie", arguments='{"title": "Interestelar"}')]
    assert seen == [
        ("reasoning", "Quer um filme. "), ("reasoning", "Vou procurar."), ("tool", "search_movie"), ("text", "Vou ver."),
    ]
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["stream"] is True
    assert "max_completion_tokens" in kwargs


@pytest.mark.asyncio
async def test_stream_failure_is_reported_like_any_other(mock_connect):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_connect.get_client.return_value = _client(side_effect=openai.APIConnectionError(request=request))

    with pytest.raises(LLMUnavailableError):
        await OpenAIGateway.generate_turn(MESSAGES, "instruções", on_stream=lambda *_: None)


@pytest.fixture
def ollama_http(mock_connect, monkeypatch):
    mock_connect.ollama_url.return_value = "http://localhost:11434"
    mock_connect.get_model.return_value = "qwen3.5:4b"
    mock_connect.thinking.return_value = True
    monkeypatch.setattr("config.connections.ollama_http_connection.AYAN_OLLAMA_NUM_CTX", 16384)

    def install(handler):
        monkeypatch.setattr(
            "data.gateway.ollama_chat_gateway.new_ollama_client",
            lambda url: httpx.AsyncClient(base_url=url, transport=httpx.MockTransport(handler)),
        )

    return install


@pytest.mark.asyncio
async def test_ollama_stream_uses_native_context_and_reports_tool_calls(ollama_http):
    def chat(request):
        assert request.url.path == "/api/chat"
        payload = json.loads(request.content)
        assert payload["model"] == "qwen3.5:4b"
        assert payload["options"]["num_ctx"] == 16384
        assert payload["options"]["num_predict"] > 1024
        assert payload["keep_alive"] == "30m"
        assert payload["stream"] is True
        assert "think" not in payload
        assert payload["tools"][0]["function"]["name"] == TOOL.name
        events = [
            {"message": {"thinking": "Vou guardar."}, "done": False},
            {"message": {"tool_calls": [
                {"function": {"name": TOOL.name, "arguments": {"content": "Prefere respostas curtas."}}},
            ]}, "done": False},
            {"message": {"content": "Combinado."}, "done": True},
        ]
        return httpx.Response(200, text="\n".join(map(json.dumps, events)))

    ollama_http(chat)
    seen = []
    turn = await OpenAIGateway.generate_turn(MESSAGES, "instruções", [TOOL], on_stream=lambda *event: seen.append(event))

    assert turn.reasoning == "Vou guardar."
    assert turn.text == "Combinado."
    call, = turn.tool_calls
    assert call.id and call.name == TOOL.name
    assert json.loads(call.arguments) == {"content": "Prefere respostas curtas."}
    assert seen == [("reasoning", "Vou guardar."), ("tool", TOOL.name), ("text", "Combinado.")]


@pytest.mark.asyncio
async def test_ollama_replays_tool_results_and_disables_thinking_for_background_calls(ollama_http):
    def chat(request):
        payload = json.loads(request.content)
        assert payload["messages"][-2]["tool_calls"] == [
            {"id": "call_1", "function": {"name": TOOL.name, "arguments": {"content": "x"}}},
        ]
        assert payload["messages"][-1] == {
            "role": "tool", "tool_name": TOOL.name, "tool_call_id": "call_1", "content": "Guardada.",
        }
        assert payload["tools"] == []
        assert payload["stream"] is False
        assert payload["think"] is False
        return httpx.Response(200, json={"message": {"content": "Feito."}, "done": True})

    ollama_http(chat)
    round_ = ToolRound([ToolCall("call_1", TOOL.name, '{"content":"x"}')], [ToolResult("call_1", "Guardada.")])

    turn = await OpenAIGateway.generate_turn(
        MESSAGES, "instruções", [TOOL], [round_], allow_tools=False, reasoning=False,
    )

    assert turn.text == "Feito."


@pytest.mark.asyncio
async def test_ollama_exposes_native_http_error(ollama_http):
    ollama_http(lambda _: httpx.Response(400, json={"error": "the prompt is longer than the context length"}))

    with pytest.raises(LLMUnavailableError, match="HTTP 400: the prompt is longer than the context length"):
        await OpenAIGateway.generate_turn(MESSAGES, "instruções")
