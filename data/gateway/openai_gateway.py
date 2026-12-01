import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager

import openai

from config.connections.openai_connection import OpenAIConnect
from data.model.agent_model import ModelTurn, ToolCall, ToolDefinition, ToolRound
from data.model.chat_model import ChatMessage
from load_env import OLLAMA_KEEP_ALIVE, OLLAMA_THINKING_MAX_TOKENS, OPENAI_MAX_OUTPUT_TOKENS

logger = logging.getLogger(__name__)


class LLMUnavailableError(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class LLMAuthenticationError(Exception):
    pass


def _describe(exc: openai.OpenAIError) -> str:
    if isinstance(exc, openai.APIStatusError):
        body_message = exc.body.get("message") if isinstance(exc.body, dict) else None
        return f"HTTP {exc.status_code}: {body_message or exc.message}"
    return f"{type(exc).__name__}: {exc}"


@contextmanager
def _translate_openai_errors(log_details: bool = True) -> Iterator[None]:
    try:
        yield
    except openai.AuthenticationError as exc:
        logger.warning("Chave OpenAI rejeitada.")
        raise LLMAuthenticationError from exc
    except openai.OpenAIError as exc:
        reason = _describe(exc)
        if log_details:
            logger.warning("Falha ao contactar a OpenAI: %s", reason)
        raise LLMUnavailableError(reason) from exc


def _to_openai_messages(
    messages: Sequence[ChatMessage], instructions: str, tool_rounds: Sequence[ToolRound]
) -> list[dict]:
    openai_messages = [{"role": "system", "content": instructions}]
    openai_messages += [{"role": message.role, "content": message.content} for message in messages]
    for tool_round in tool_rounds:
        openai_messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}
                for call in tool_round.calls
            ],
        })
        openai_messages += [
            {"role": "tool", "tool_call_id": result.call_id, "content": result.output}
            for result in tool_round.results
        ]
    return openai_messages


def _to_openai_tool(tool: ToolDefinition) -> dict:
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters},
    }


StreamListener = Callable[[str, str], None]


def _reasoning_of(message) -> str:
    """O Ollama põe o raciocínio num campo fora do padrão da OpenAI ("reasoning")."""
    value = getattr(message, "reasoning", None) or (getattr(message, "model_extra", None) or {}).get("reasoning")
    return value if isinstance(value, str) else ""


async def _stream_turn(client, request: dict, on_stream: StreamListener) -> ModelTurn:
    text: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict] = {}
    with _translate_openai_errors():
        stream = await client.chat.completions.create(**request, stream=True)
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if piece := _reasoning_of(delta):
                reasoning.append(piece)
                on_stream("reasoning", piece)
            if delta.content:
                text.append(delta.content)
                on_stream("text", delta.content)
            # Um pedido de ferramenta pode chegar partido em vários bocados com o mesmo índice.
            for part in delta.tool_calls or []:
                call = calls.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
                if part.id:
                    call["id"] = part.id
                if part.function:
                    if part.function.name and not call["name"]:
                        on_stream("tool", part.function.name)
                    call["name"] += part.function.name or ""
                    call["arguments"] += part.function.arguments or ""
    return ModelTurn(
        text="".join(text),
        tool_calls=[ToolCall(**calls[index]) for index in sorted(calls) if calls[index]["name"]],
        reasoning="".join(reasoning),
    )


class OpenAIGateway:
    @staticmethod
    def configure(
        api_key: str | None, model: str | None, ollama_url: str | None = None, thinking: bool = False
    ) -> None:
        OpenAIConnect.configure(api_key, model, ollama_url, thinking)

    @staticmethod
    async def close() -> None:
        await OpenAIConnect.close()

    @staticmethod
    async def generate_turn(
        messages: Sequence[ChatMessage],
        instructions: str,
        tools: Sequence[ToolDefinition] = (),
        tool_rounds: Sequence[ToolRound] = (),
        allow_tools: bool = True,
        on_stream: StreamListener | None = None,
        reasoning: bool = True,
    ) -> ModelTurn:
        """Uma volta do modelo. Com `on_stream`, recebe a resposta aos bocados e avisa à medida
        que chega raciocínio ("reasoning"), texto ("text") ou um pedido de ferramenta ("tool")."""
        client = OpenAIConnect.get_client()
        request = {
            "model": OpenAIConnect.get_model(),
            "messages": _to_openai_messages(messages, instructions, tool_rounds),
        }
        if OpenAIConnect.is_local():
            # Mantém o modelo carregado entre mensagens (o Ollama descarrega-o após 5 min por omissão).
            request["extra_body"] = {"keep_alive": OLLAMA_KEEP_ALIVE}
            # A API compatível do Ollama só conhece max_tokens e não tem "store".
            # Tarefas de fundo (resumos, memória) passam reasoning=False: não precisam de pensar.
            if reasoning and OpenAIConnect.thinking():
                # Raciocinar gasta muitos tokens antes da resposta (medido: ~2000 numa pergunta simples).
                request["max_tokens"] = OLLAMA_THINKING_MAX_TOKENS
            else:
                request["max_tokens"] = OPENAI_MAX_OUTPUT_TOKENS
                # Sem isto, modelos que "pensam" (qwen3.5, ...) gastavam o limite todo a raciocinar e
                # devolviam resposta vazia. "none" desliga o raciocínio; os outros modelos ignoram-no.
                request["reasoning_effort"] = "none"
        else:
            request["max_completion_tokens"] = OPENAI_MAX_OUTPUT_TOKENS
            request["store"] = False
        if tools:
            request["tools"] = [_to_openai_tool(tool) for tool in tools]
            request["tool_choice"] = "auto" if allow_tools else "none"

        if on_stream is not None:
            return await _stream_turn(client, request, on_stream)

        with _translate_openai_errors():
            completion = await client.chat.completions.create(**request)

        message = completion.choices[0].message
        return ModelTurn(
            text=message.content or "",
            tool_calls=[
                ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments)
                for call in message.tool_calls or []
                if call.type == "function"
            ],
            reasoning=_reasoning_of(message),
        )

    @staticmethod
    async def list_model_ids(api_key: str | None = None) -> list[str]:
        if api_key is not None:
            async with OpenAIConnect.create_client(api_key) as candidate:
                with _translate_openai_errors(log_details=False):
                    return [model.id async for model in candidate.models.list()]
        client = OpenAIConnect.get_client()
        with _translate_openai_errors():
            return [model.id async for model in client.models.list()]

    @staticmethod
    async def list_ollama_model_ids(base_url: str) -> list[str]:
        """Modelos instalados localmente no Ollama em base_url."""
        async with OpenAIConnect.create_ollama_client(base_url) as candidate:
            with _translate_openai_errors(log_details=False):
                return [model.id async for model in candidate.models.list()]
