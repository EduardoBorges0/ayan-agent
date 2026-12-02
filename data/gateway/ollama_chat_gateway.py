import json
from collections.abc import Callable, Sequence
from uuid import uuid4

import httpx

from config.connections.ollama_http_connection import new_ollama_client, ollama_context_options
from data.gateway.ollama_model_gateway import OllamaUnavailableError
from data.model.agent_model import ModelTurn, ToolCall, ToolRound
from load_env import OLLAMA_KEEP_ALIVE, OLLAMA_THINKING_MAX_TOKENS, OLLAMA_TIMEOUT_SECONDS, OPENAI_MAX_OUTPUT_TOKENS


def _tool_messages(tool_rounds: Sequence[ToolRound]) -> list[dict]:
    messages = []
    for tool_round in tool_rounds:
        names = {call.id: call.name for call in tool_round.calls}
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": call.id, "function": {"name": call.name, "arguments": json.loads(call.arguments)}}
                for call in tool_round.calls
            ],
        })
        messages.extend(
            {"role": "tool", "content": result.output, "tool_name": names[result.call_id], "tool_call_id": result.call_id}
            for result in tool_round.results
        )
    return messages


async def generate_turn(
    base_url: str,
    model: str,
    messages: list[dict],
    tools: list[dict],
    tool_rounds: Sequence[ToolRound],
    thinking: bool,
    on_stream: Callable[[str, str], None] | None,
) -> ModelTurn:
    request = {
        "model": model,
        "messages": [*messages, *_tool_messages(tool_rounds)],
        "tools": tools,
        "stream": on_stream is not None,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {
            **ollama_context_options(),
            "num_predict": OLLAMA_THINKING_MAX_TOKENS if thinking else OPENAI_MAX_OUTPUT_TOKENS,
        },
    }
    # Deixa o modelo escolher o modo de raciocínio quando ativado na app.
    if not thinking:
        request["think"] = False

    text: list[str] = []
    reasoning: list[str] = []
    calls: list[ToolCall] = []
    done = False
    try:
        async with new_ollama_client(base_url) as client:
            async with client.stream("POST", "/api/chat", json=request, timeout=OLLAMA_TIMEOUT_SECONDS) as response:
                if not response.is_success:
                    detail = (await response.aread()).decode(errors="replace")
                    try:
                        error = json.loads(detail)
                    except ValueError:
                        error = None
                    message = error.get("error") if isinstance(error, dict) else None
                    raise OllamaUnavailableError(f"HTTP {response.status_code}: {message or response.reason_phrase}")
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if error := event.get("error"):
                        raise OllamaUnavailableError(error)
                    message = event.get("message") or {}
                    if piece := message.get("thinking"):
                        reasoning.append(piece)
                        if on_stream:
                            on_stream("reasoning", piece)
                    if piece := message.get("content"):
                        text.append(piece)
                        if on_stream:
                            on_stream("text", piece)
                    for call in message.get("tool_calls") or []:
                        function = call["function"]
                        name = function["name"]
                        calls.append(ToolCall(
                            id=call.get("id") or uuid4().hex,
                            name=name,
                            arguments=json.dumps(function["arguments"], ensure_ascii=False),
                        ))
                        if on_stream:
                            on_stream("tool", name)
                    if event.get("done"):
                        done = True
                        break
    except httpx.HTTPError as exc:
        raise OllamaUnavailableError(f"{type(exc).__name__}: {exc}") from exc
    except (ValueError, AttributeError, KeyError, TypeError) as exc:
        raise OllamaUnavailableError("resposta inesperada do Ollama") from exc
    if not done:
        raise OllamaUnavailableError("resposta incompleta do Ollama")
    return ModelTurn(text="".join(text), reasoning="".join(reasoning), tool_calls=calls)
