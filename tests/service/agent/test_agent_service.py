from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from data.gateway.openai_gateway import LLMUnavailableError
from data.model.agent_model import AgentTool, ModelTurn, ToolCall, ToolContext, ToolDefinition, ToolOutcome
from data.model.chat_model import ChatMessage
from data.model.memory_model import Memory
from service.agent.agent_service import AGENT_INSTRUCTIONS, MAX_TOOL_ROUNDS, AgentService
from service.personality_service import DEFAULT_PERSONALITY

USER_MESSAGES = [ChatMessage(role="user", content="Que ficheiros há aqui?")]
CONTEXT = ToolContext(
    workspace=Path("C:/projetos/demo"),
    confirm=lambda _: False,
    approved_folders={Path("C:/projetos/demo").resolve()},
)


@pytest.fixture(autouse=True)
def mock_personality():
    with patch("service.agent.agent_service.PersonalityService") as mock_service:
        mock_service.get_personality = AsyncMock(return_value={"success": True, "data": DEFAULT_PERSONALITY})
        yield mock_service


def _no_memories() -> AsyncMock:
    return AsyncMock(return_value={"success": True, "data": []})


def _summary(text: str | None = None) -> AsyncMock:
    return AsyncMock(return_value={"success": True, "data": text})


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_instructions_include_memories_and_current_folder(mock_gateway, mock_memory):
    mock_memory.list_memories = AsyncMock(return_value={
        "success": True, "data": [Memory(id=7, content="Trabalha na Almovi.", created_at="2026-10-26")],
    })
    mock_memory.get_summary = _summary()
    mock_gateway.generate_turn = AsyncMock(return_value=ModelTurn(text="Olá!"))

    await AgentService.reply(USER_MESSAGES, CONTEXT)

    instructions = mock_gateway.generate_turn.call_args.args[1]
    assert "[7] Trabalha na Almovi." in instructions
    assert f"Pasta atual: {CONTEXT.workspace}" in instructions


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_all_tools_are_offered_to_the_model(mock_gateway, mock_memory, monkeypatch):
    monkeypatch.setattr("data.gateway.knowledge_gateway.get_pinecone_settings", lambda: ("", "", ""))
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    mock_gateway.generate_turn = AsyncMock(return_value=ModelTurn(text="Olá!"))

    await AgentService.reply(USER_MESSAGES, CONTEXT)

    offered = {tool.name for tool in mock_gateway.generate_turn.call_args.args[2]}
    assert offered == {
        "save_memory", "forget_memory", "update_personality", "read_file", "list_directory", "run_powershell",
    }


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_tool_result_is_sent_back_and_event_is_reported(mock_gateway, mock_memory):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    mock_gateway.generate_turn = AsyncMock(side_effect=[
        ModelTurn(text="", tool_calls=[ToolCall("c1", "list_directory", '{"path": "."}')]),
        ModelTurn(text="Há dois ficheiros."),
    ])

    with patch("service.agent.computer_tools.FilesystemGateway") as mock_fs:
        mock_fs.list_directory.return_value = []
        result = await AgentService.reply(USER_MESSAGES, CONTEXT)

    assert result["data"].reply == "Há dois ficheiros."
    assert result["data"].events == [f"Listei {CONTEXT.workspace.resolve()}"]
    tool_rounds = mock_gateway.generate_turn.call_args_list[1].args[3]
    assert tool_rounds[0].results[0].output.endswith("(pasta vazia)")


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_session_tools_are_offered_and_dispatched(mock_gateway, mock_memory):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    session_tool = AgentTool(
        ToolDefinition(name="tmdb__search_movies", description="Pesquisa.", parameters={"type": "object"}),
        AsyncMock(return_value=ToolOutcome("Matrix (1999)", "Usei tmdb.search_movies")),
    )
    context = ToolContext(workspace=CONTEXT.workspace, confirm=lambda _: True, session_tools=(session_tool,))
    mock_gateway.generate_turn = AsyncMock(side_effect=[
        ModelTurn(text="", tool_calls=[ToolCall("c1", "tmdb__search_movies", '{"query": "matrix"}')]),
        ModelTurn(text="Encontrei o Matrix."),
    ])

    result = await AgentService.reply(USER_MESSAGES, context)

    offered = {tool.name for tool in mock_gateway.generate_turn.call_args_list[0].args[2]}
    assert "tmdb__search_movies" in offered
    session_tool.run.assert_awaited_once_with('{"query": "matrix"}', context)
    assert result["data"].events == ["Usei tmdb.search_movies"]


@pytest.mark.asyncio
@pytest.mark.parametrize("call, expected_output", [
    (ToolCall("c1", "read_file", "isto não é json"), "Erro: argumentos inválidos. Argumentos esperados: path."),
    (ToolCall("c1", "forget_memory", '{"memory_id": "dois"}'), "Erro: argumentos inválidos. Argumentos esperados: memory_id."),
    (ToolCall("c1", "delete_everything", "{}"), "Erro: ferramenta desconhecida."),
])
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_bad_tool_calls_return_error_to_model(mock_gateway, mock_memory, call, expected_output):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    mock_gateway.generate_turn = AsyncMock(side_effect=[ModelTurn(text="", tool_calls=[call]), ModelTurn(text="Ok.")])

    result = await AgentService.reply(USER_MESSAGES, CONTEXT)

    assert result["success"] is True
    output = mock_gateway.generate_turn.call_args_list[1].args[3][0].results[0].output
    assert output == expected_output


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_tools_are_disabled_on_the_last_round(mock_gateway, mock_memory):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    looping_turn = ModelTurn(text="", tool_calls=[ToolCall("c1", "unknown_tool", "{}")])
    mock_gateway.generate_turn = AsyncMock(side_effect=[looping_turn] * MAX_TOOL_ROUNDS + [ModelTurn(text="Fim.")])

    result = await AgentService.reply(USER_MESSAGES, CONTEXT)

    assert result["data"].reply == "Fim."
    allow_tools = [call.kwargs["allow_tools"] for call in mock_gateway.generate_turn.call_args_list]
    assert allow_tools == [True] * MAX_TOOL_ROUNDS + [False]


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_llm_failure_returns_reason(mock_gateway, mock_memory):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    mock_gateway.generate_turn = AsyncMock(side_effect=LLMUnavailableError("HTTP 404: modelo sem acesso"))

    result = await AgentService.reply(USER_MESSAGES, CONTEXT)

    assert result == {"success": False, "error": "llm_unavailable", "detail": "HTTP 404: modelo sem acesso"}


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_instructions_include_current_personality(mock_gateway, mock_memory, mock_personality):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    mock_personality.get_personality = AsyncMock(return_value={"success": True, "data": "Fazes piadas sobre os temas."})
    mock_gateway.generate_turn = AsyncMock(return_value=ModelTurn(text="Olá!"))

    await AgentService.reply(USER_MESSAGES, CONTEXT)

    instructions = mock_gateway.generate_turn.call_args.args[1]
    assert instructions.endswith("Personalidade atual:\nFazes piadas sobre os temas.")


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_unreadable_personality_falls_back_to_default_and_warns_user(mock_gateway, mock_memory, mock_personality):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    mock_personality.get_personality = AsyncMock(return_value={"success": False, "error": "personality_unreadable"})
    mock_gateway.generate_turn = AsyncMock(return_value=ModelTurn(text="Olá!"))

    result = await AgentService.reply(USER_MESSAGES, CONTEXT)

    assert mock_gateway.generate_turn.call_args.args[1].endswith(f"Personalidade atual:\n{DEFAULT_PERSONALITY}")
    assert result["success"] is True
    assert result["data"].events == ["Não consegui ler o ficheiro da personalidade; usei a personalidade padrão."]


@pytest.mark.asyncio
@patch("service.agent.personality_tools.PersonalityService")
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_updated_personality_is_used_in_the_same_reply(mock_gateway, mock_memory, mock_tool_service, mock_personality):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    mock_personality.get_personality = AsyncMock(side_effect=[
        {"success": True, "data": "Antiga."},
        {"success": True, "data": "Fazes piadas sobre os temas."},
    ])
    mock_tool_service.update_personality = AsyncMock(return_value={"success": True, "data": "Fazes piadas sobre os temas."})
    mock_gateway.generate_turn = AsyncMock(side_effect=[
        ModelTurn(text="", tool_calls=[ToolCall("c1", "update_personality", '{"content": "Fazes piadas sobre os temas."}')]),
        ModelTurn(text="Feito, e prometo piadas!"),
    ])

    result = await AgentService.reply(USER_MESSAGES, CONTEXT)

    first_instructions, second_instructions = (call.args[1] for call in mock_gateway.generate_turn.call_args_list)
    assert first_instructions.endswith("Personalidade atual:\nAntiga.")
    assert second_instructions.endswith("Personalidade atual:\nFazes piadas sobre os temas.")
    assert result["data"].events == ["Atualizei a minha personalidade (vê-a com /personalidade)."]


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_instructions_include_memory_summary_before_recent_memories(mock_gateway, mock_memory):
    mock_memory.list_memories = AsyncMock(return_value={
        "success": True, "data": [Memory(id=9, content="Gosta de tópicos.", created_at="2026-10-26")],
    })
    mock_memory.get_summary = _summary("Trabalha em TI e prefere respostas curtas.")
    mock_gateway.generate_turn = AsyncMock(return_value=ModelTurn(text="Olá!"))

    await AgentService.reply(USER_MESSAGES, CONTEXT)

    instructions = mock_gateway.generate_turn.call_args.args[1]
    assert "Trabalha em TI e prefere respostas curtas." in instructions
    assert instructions.index("Trabalha em TI") < instructions.index("[9] Gosta de tópicos.")


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_instructions_include_conversation_summary_when_given(mock_gateway, mock_memory):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    mock_gateway.generate_turn = AsyncMock(return_value=ModelTurn(text="Olá!"))

    await AgentService.reply(USER_MESSAGES, CONTEXT, conversation_summary="Falámos do servidor MCP do Last.fm.")

    instructions = mock_gateway.generate_turn.call_args.args[1]
    assert "Falámos do servidor MCP do Last.fm." in instructions


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_instructions_have_no_summary_sections_when_there_are_none(mock_gateway, mock_memory):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    mock_gateway.generate_turn = AsyncMock(return_value=ModelTurn(text="Olá!"))

    await AgentService.reply(USER_MESSAGES, CONTEXT)

    instructions = mock_gateway.generate_turn.call_args.args[1]
    assert "Resumo da memória (memórias antigas" not in instructions
    assert "Resumo da conversa até agora" not in instructions


def test_instructions_tell_the_model_not_to_repeat_results_the_user_already_saw():
    rule = AGENT_INSTRUCTIONS.split("Servidores MCP:")[1]

    assert "outfit__search_outfit_pieces" in rule
    assert "não o repitas, não o resumas nem o reescrevas" in rule


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_tool_displays_are_returned_untouched_next_to_the_models_short_reply(mock_gateway, mock_memory):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    shown = "Nome: A\nSite: B\nLink: https://x.example"
    tool = AgentTool(
        ToolDefinition(name="outfit__search_outfit_pieces", description="Pesquisa.", parameters={"type": "object"}),
        AsyncMock(return_value=ToolOutcome("[já visto]\n\n" + shown, "Usei outfit.search_outfit_pieces", display=shown)),
    )
    context = ToolContext(workspace=CONTEXT.workspace, confirm=lambda _: True, session_tools=(tool,))
    mock_gateway.generate_turn = AsyncMock(side_effect=[
        ModelTurn(text="", tool_calls=[ToolCall("c1", "outfit__search_outfit_pieces", "{}")]),
        ModelTurn(text="Queres mais resultados?"),
    ])

    result = await AgentService.reply(USER_MESSAGES, context)

    reply = result["data"]
    assert reply.displays == [shown] and reply.reply == "Queres mais resultados?"
    sent_back = mock_gateway.generate_turn.call_args_list[1].args[3][0].results[0].output
    assert shown in sent_back and sent_back.startswith("[já visto]")


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_an_empty_model_reply_is_fine_when_the_user_already_got_the_result(mock_gateway, mock_memory):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    tool = AgentTool(
        ToolDefinition(name="outfit__search_outfit_pieces", description="Pesquisa.", parameters={"type": "object"}),
        AsyncMock(return_value=ToolOutcome("saída", "Usei outfit.search_outfit_pieces", display="resultado")),
    )
    context = ToolContext(workspace=CONTEXT.workspace, confirm=lambda _: True, session_tools=(tool,))
    mock_gateway.generate_turn = AsyncMock(side_effect=[
        ModelTurn(text="", tool_calls=[ToolCall("c1", "outfit__search_outfit_pieces", "{}")]),
        ModelTurn(text="  "),
    ])

    result = await AgentService.reply(USER_MESSAGES, context)

    assert result["success"] is True and result["data"].displays == ["resultado"]


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_live_phases_and_batched_reasoning_follow_what_the_model_is_doing(mock_gateway, mock_memory, monkeypatch):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    clock = {"now": 0.0}
    monkeypatch.setattr("service.agent.agent_service._now", lambda: clock["now"])

    async def generate(*_args, on_stream=None, **_kwargs):
        # O raciocínio começa aos 10 s e cada bocado chega 0,1 s depois do anterior.
        for second, piece in [(10.0, "Ele "), (10.1, "quer "), (10.3, "um "), (10.4, "filme.")]:
            clock["now"] = second
            on_stream("reasoning", piece)
        clock["now"] = 12.5
        on_stream("text", "Que tal ")
        on_stream("text", "Interestelar?")
        return ModelTurn(text="Que tal Interestelar?", reasoning="Ele quer um filme.")

    mock_gateway.generate_turn = generate
    events = []

    result = await AgentService.reply(USER_MESSAGES, CONTEXT, progress=lambda event, **data: events.append((event, data)))

    assert result["success"] is True
    assert events == [
        ("agent_phase", {"phase": "thinking"}),
        ("agent_phase", {"phase": "reasoning"}),
        ("reasoning_delta", {"text": "Ele quer um "}),  # 0,3 s depois de começar: sai o lote
        ("reasoning_delta", {"text": "filme."}),  # o resto sai antes de mudar de fase
        ("reasoning_finished", {"seconds": 2.5}),  # dos 10 s aos 12,5 s
        ("agent_phase", {"phase": "writing"}),
    ]


@pytest.mark.asyncio
@patch("service.agent.agent_service.MemoryService")
@patch("service.agent.agent_service.OpenAIGateway")
async def test_reasoning_that_ends_in_a_tool_call_is_timed_before_the_tool_runs(mock_gateway, mock_memory, monkeypatch):
    mock_memory.list_memories = _no_memories()
    mock_memory.get_summary = _summary()
    clock = {"now": 0.0}
    monkeypatch.setattr("service.agent.agent_service._now", lambda: clock["now"])
    turns = iter([
        ModelTurn(text="", tool_calls=[ToolCall(id="c1", name="ferramenta_inexistente", arguments="{}")]),
        ModelTurn(text="Pronto."),
    ])

    async def generate(*_args, on_stream=None, **_kwargs):
        turn = next(turns)
        if turn.tool_calls:
            clock["now"] = 1.0
            on_stream("reasoning", "Preciso de procurar.")
            clock["now"] = 4.0
            on_stream("tool", "ferramenta_inexistente")
            clock["now"] = 60.0  # a ferramenta demora: não conta como raciocínio
        return turn

    mock_gateway.generate_turn = generate
    events = []

    await AgentService.reply(USER_MESSAGES, CONTEXT, progress=lambda event, **data: events.append((event, data)))

    assert ("reasoning_finished", {"seconds": 3.0}) in events
    phases = [data["phase"] for event, data in events if event == "agent_phase"]
    assert phases == ["thinking", "reasoning", "analyzing"]
