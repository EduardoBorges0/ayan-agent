import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from cli.chat_cli import _build_parser, configure_lastfm, configure_serpapi, configure_tmdb, confirm_action, run_chat
from data.model.agent_model import AgentReply, AgentTool, ToolContext, ToolDefinition
from data.model.chat_model import ChatMessage, CompactedConversation
from data.model.memory_model import Memory

CONTEXT = ToolContext(workspace=Path("."), confirm=lambda _: False)


def _scripted_input(*lines: str):
    remaining = list(lines)

    def read_line(_prompt: str) -> str:
        if not remaining:
            raise EOFError
        return remaining.pop(0)

    return read_line


def _ok(reply: str) -> dict:
    return {"success": True, "data": AgentReply(reply=reply)}


def test_confirm_action_shows_action_and_accepts_only_explicit_yes():
    output: list[str] = []

    assert confirm_action("executar no PowerShell:\n    Get-Date", lambda _: "s", output.append) is True
    assert confirm_action("executar", lambda _: "Sim", lambda _: None) is True
    assert confirm_action("executar", lambda _: "", lambda _: None) is False
    assert confirm_action("executar", lambda _: "talvez", lambda _: None) is False
    assert "Get-Date" in output[0]


@patch("service.agent.agent_session_service.AgentService")
def test_tool_context_is_passed_to_agent(mock_service):
    mock_service.reply = AsyncMock(return_value=_ok("Olá!"))

    run_chat(_scripted_input("Olá"), lambda _: None, asyncio.run, CONTEXT)

    assert mock_service.reply.call_args.args[1] is CONTEXT


@patch("service.agent.agent_session_service.AgentService")
def test_second_message_is_sent_with_previous_turns_as_history(mock_service):
    mock_service.reply = AsyncMock(side_effect=[_ok("Olá!"), _ok("Das 9h às 18h.")])
    output: list[str] = []

    run_chat(_scripted_input("Olá", "Qual é o horário?", "/sair"), output.append, asyncio.run, CONTEXT)

    sent = mock_service.reply.call_args_list[1].args[0]
    assert [(m.role, m.content) for m in sent] == [
        ("user", "Olá"),
        ("assistant", "Olá!"),
        ("user", "Qual é o horário?"),
    ]
    assert "\nAyan: Das 9h às 18h." in output


@patch("service.agent.agent_session_service.AgentService")
def test_rejected_api_key_shows_config_hint_and_drops_failed_message(mock_service):
    mock_service.reply = AsyncMock(
        side_effect=[{"success": False, "error": "llm_auth_failed"}, _ok("Olá!")]
    )
    output: list[str] = []

    run_chat(_scripted_input("Primeira", "Segunda"), output.append, asyncio.run, CONTEXT)

    assert any("ayan config" in line for line in output)
    sent = mock_service.reply.call_args_list[1].args[0]
    assert [m.content for m in sent] == ["Segunda"]


@patch("service.agent.agent_session_service.AgentService")
def test_openai_failure_shows_reason_given_by_openai(mock_service):
    mock_service.reply = AsyncMock(return_value={
        "success": False, "error": "llm_unavailable", "detail": "HTTP 429: You exceeded your current quota.",
    })
    output: list[str] = []

    run_chat(_scripted_input("Olá"), output.append, asyncio.run, CONTEXT)

    assert any("HTTP 429: You exceeded your current quota." in line for line in output)


@patch("service.agent.agent_session_service.AgentService")
def test_clear_command_starts_a_new_conversation(mock_service):
    mock_service.reply = AsyncMock(side_effect=[_ok("Olá!"), _ok("Nova conversa.")])

    run_chat(_scripted_input("Olá", "/limpar", "Outra coisa"), lambda _: None, asyncio.run, CONTEXT)

    sent = mock_service.reply.call_args_list[1].args[0]
    assert [m.content for m in sent] == ["Outra coisa"]


@patch("service.agent.agent_session_service.AgentService")
def test_memory_events_are_shown_before_reply(mock_service):
    mock_service.reply = AsyncMock(return_value={
        "success": True,
        "data": AgentReply(reply="Combinado.", events=["Guardei na memória: Prefere tópicos."]),
    })
    output: list[str] = []

    run_chat(_scripted_input("Responde sempre em tópicos"), output.append, asyncio.run, CONTEXT)

    event_index = output.index("  · Guardei na memória: Prefere tópicos.")
    assert output.index("\nAyan: Combinado.") > event_index


@patch("service.agent.agent_session_service.MemoryService")
@patch("service.agent.agent_session_service.AgentService")
def test_memory_command_lists_memories_without_calling_the_model(mock_agent, mock_memory):
    mock_agent.reply = AsyncMock()
    mock_memory.get_summary = AsyncMock(return_value={"success": True, "data": None})
    mock_memory.list_memories = AsyncMock(return_value={
        "success": True, "data": [Memory(id=4, content="Trabalha na Almovi.", created_at="2026-10-26")],
    })
    output: list[str] = []

    run_chat(_scripted_input("/memoria"), output.append, asyncio.run, CONTEXT)

    assert "    4) Trabalha na Almovi." in output
    mock_agent.reply.assert_not_called()


@patch("service.agent.agent_session_service.MemoryService")
@patch("service.agent.agent_session_service.AgentService")
def test_forget_command_deletes_memory_by_number(mock_agent, mock_memory):
    mock_memory.forget = AsyncMock(return_value={
        "success": True, "data": Memory(id=4, content="Trabalha na Almovi.", created_at="2026-10-26"),
    })
    output: list[str] = []

    run_chat(_scripted_input("/esquecer 4", "/esquecer abc"), output.append, asyncio.run, CONTEXT)

    mock_memory.forget.assert_awaited_once_with(4)
    assert "Esqueci: Trabalha na Almovi." in output
    assert any(line.startswith("Usa: /esquecer N") for line in output)


@patch("service.agent.agent_session_service.MemoryService")
@patch("service.agent.agent_session_service.AgentService")
def test_command_is_recognized_even_with_byte_order_mark_from_piped_input(mock_agent, mock_memory):
    mock_agent.reply = AsyncMock()
    mock_memory.get_summary = AsyncMock(return_value={"success": True, "data": None})
    mock_memory.list_memories = AsyncMock(return_value={"success": True, "data": []})

    run_chat(_scripted_input("﻿/memoria"), lambda _: None, asyncio.run, CONTEXT)

    mock_agent.reply.assert_not_called()
    mock_memory.list_memories.assert_awaited_once()


@patch("service.agent.agent_session_service.PersonalityService")
@patch("service.agent.agent_session_service.AgentService")
def test_personality_command_shows_current_personality_without_calling_the_model(mock_agent, mock_personality):
    mock_agent.reply = AsyncMock()
    mock_personality.get_personality = AsyncMock(
        return_value={"success": True, "data": "Fazes piadas.\nUsas exemplos simples."}
    )
    output: list[str] = []

    run_chat(_scripted_input("/personalidade"), output.append, asyncio.run, CONTEXT)

    assert "  Fazes piadas." in output
    assert "  Usas exemplos simples." in output
    mock_agent.reply.assert_not_called()


@patch("service.agent.agent_session_service.PersonalityService")
@patch("service.agent.agent_session_service.AgentService")
def test_personality_command_explains_when_file_cannot_be_read(mock_agent, mock_personality):
    mock_personality.get_personality = AsyncMock(return_value={"success": False, "error": "personality_unreadable"})
    output: list[str] = []

    run_chat(_scripted_input("/personalidade"), output.append, asyncio.run, CONTEXT)

    assert any("Não consegui ler" in line and "UTF-8" in line for line in output)
    mock_agent.reply.assert_not_called()


def test_mcp_command_lists_session_tools_and_their_approval(monkeypatch):
    tools = tuple(
        AgentTool(ToolDefinition(name=name, description="", parameters={}), AsyncMock())
        for name in ("tmdb__search_movies", "tmdb__get_trending")
    )
    context = ToolContext(workspace=Path("."), confirm=lambda _: False, session_tools=tools,
                          approved_tools={"tmdb__search_movies"})
    output: list[str] = []

    run_chat(_scripted_input("/mcp"), output.append, asyncio.run, context)

    assert "  tmdb__search_movies (aprovada nesta sessão)" in output
    assert "  tmdb__get_trending (pede aprovação)" in output


def test_mcp_add_command_keeps_server_arguments_after_the_command():
    args = _build_parser().parse_args(
        ["mcp", "add", "tmdb", "--cwd", "C:/tmdb-mcp", "C:/tmdb-mcp/.venv/Scripts/python.exe", "-m", "tmdb_mcp"]
    )

    assert (args.name, args.cwd, args.server_command) == ("tmdb", "C:/tmdb-mcp", "C:/tmdb-mcp/.venv/Scripts/python.exe")
    assert args.server_args == ["-m", "tmdb_mcp"]


@patch("cli.chat_cli.CredentialsService.validate_key", new_callable=AsyncMock)
@patch("service.credentials_service.settings_gateway")
def test_tmdb_step_is_skipped_with_enter(mock_settings, mock_credentials):
    mock_settings.get_tmdb_api_key.return_value = None

    configure_tmdb(asyncio.run, read_secret=lambda _: "", write=lambda _: None)

    mock_credentials.assert_not_awaited()
    mock_settings.save_tmdb_api_key.assert_not_called()


@patch("cli.chat_cli.CredentialsService.validate_key", new_callable=AsyncMock)
@patch("service.credentials_service.settings_gateway")
def test_tmdb_key_is_saved_only_after_tmdb_accepts_it(mock_settings, mock_credentials):
    mock_settings.get_tmdb_api_key.return_value = None
    mock_credentials.side_effect = [
        {"success": False, "error": "invalid_key"},
        {"success": True, "data": "chave-boa"},
    ]
    output: list[str] = []

    configure_tmdb(asyncio.run, read_secret=_scripted_input("chave-errada", "chave-boa"), write=output.append)

    mock_settings.save_tmdb_api_key.assert_called_once_with("chave-boa")
    assert any("rejeitou" in line for line in output)


@patch("cli.chat_cli.CredentialsService.validate_key", new_callable=AsyncMock)
@patch("service.credentials_service.settings_gateway")
def test_tmdb_step_gives_up_when_tmdb_cannot_be_reached(mock_settings, mock_credentials):
    mock_settings.get_tmdb_api_key.return_value = None
    mock_credentials.return_value = {"success": False, "error": "tmdb_unavailable", "detail": "ConnectError"}
    read_secret = MagicMock(return_value="uma-chave")

    configure_tmdb(asyncio.run, read_secret=read_secret, write=lambda _: None)

    read_secret.assert_called_once()
    mock_settings.save_tmdb_api_key.assert_not_called()


@patch("service.agent.agent_session_service.AgentService")
def test_too_long_message_is_not_sent(mock_service):
    mock_service.reply = AsyncMock()
    output: list[str] = []

    run_chat(_scripted_input("x" * 8001), output.append, asyncio.run, CONTEXT)

    mock_service.reply.assert_not_called()
    assert any("demasiado longa" in line for line in output)


@patch("cli.chat_cli.CredentialsService.validate_key", new_callable=AsyncMock)
@patch("service.credentials_service.settings_gateway")
def test_lastfm_step_is_skipped_with_enter(mock_settings, mock_credentials):
    mock_settings.get_lastfm_api_key.return_value = None

    configure_lastfm(asyncio.run, read_secret=lambda _: "", write=lambda _: None)

    mock_credentials.assert_not_awaited()
    mock_settings.save_lastfm_api_key.assert_not_called()


@patch("cli.chat_cli.CredentialsService.validate_key", new_callable=AsyncMock)
@patch("service.credentials_service.settings_gateway")
def test_lastfm_key_is_saved_only_after_lastfm_accepts_it(mock_settings, mock_credentials):
    mock_settings.get_lastfm_api_key.return_value = None
    mock_credentials.side_effect = [
        {"success": False, "error": "invalid_key"},
        {"success": True, "data": "chave-boa"},
    ]
    output: list[str] = []

    configure_lastfm(asyncio.run, read_secret=_scripted_input("chave-errada", "chave-boa"), write=output.append)

    mock_settings.save_lastfm_api_key.assert_called_once_with("chave-boa")
    assert any("rejeitou" in line for line in output)


@patch("cli.chat_cli.CredentialsService.validate_key", new_callable=AsyncMock)
@patch("service.credentials_service.settings_gateway")
def test_lastfm_step_gives_up_when_lastfm_cannot_be_reached(mock_settings, mock_credentials):
    mock_settings.get_lastfm_api_key.return_value = None
    mock_credentials.return_value = {"success": False, "error": "lastfm_unavailable", "detail": "falha de rede (ConnectError)"}
    read_secret = MagicMock(return_value="uma-chave")

    configure_lastfm(asyncio.run, read_secret=read_secret, write=lambda _: None)

    read_secret.assert_called_once()
    mock_settings.save_lastfm_api_key.assert_not_called()


@patch("service.agent.agent_session_service.MemoryService")
@patch("service.agent.agent_session_service.AgentService")
def test_memory_command_shows_summary_before_recent_memories(mock_agent, mock_memory):
    mock_agent.reply = AsyncMock()
    mock_memory.get_summary = AsyncMock(return_value={"success": True, "data": "Trabalha em TI."})
    mock_memory.list_memories = AsyncMock(return_value={
        "success": True, "data": [Memory(id=4, content="Gosta de tópicos.", created_at="2026-10-26")],
    })
    output: list[str] = []

    run_chat(_scripted_input("/memoria"), output.append, asyncio.run, CONTEXT)

    assert output.index("    Trabalha em TI.") < output.index("    4) Gosta de tópicos.")


@patch("service.agent.agent_session_service.ConversationSummaryService")
@patch("service.agent.agent_session_service.AgentService")
def test_compacted_history_and_summary_are_what_the_agent_receives(mock_agent, mock_summary):
    recent = [ChatMessage(role="user", content="Mensagem recente")]
    mock_summary.compact = AsyncMock(return_value={
        "success": True, "data": CompactedConversation(summary="Falámos de música.", messages=recent),
    })
    mock_agent.reply = AsyncMock(return_value=_ok("Certo."))

    run_chat(_scripted_input("Olá"), lambda _: None, asyncio.run, CONTEXT)

    assert [m.content for m in mock_agent.reply.call_args.args[0]] == ["Mensagem recente"]
    assert mock_agent.reply.call_args.kwargs["conversation_summary"] == "Falámos de música."


@patch("service.agent.agent_session_service.ConversationSummaryService")
@patch("service.agent.agent_session_service.AgentService")
def test_failed_summary_does_not_block_the_conversation(mock_agent, mock_summary):
    mock_summary.compact = AsyncMock(return_value={"success": False, "error": "llm_unavailable"})
    mock_agent.reply = AsyncMock(return_value=_ok("Certo."))
    output: list[str] = []

    run_chat(_scripted_input("Olá"), output.append, asyncio.run, CONTEXT)

    assert [m.content for m in mock_agent.reply.call_args.args[0]] == ["Olá"]
    assert mock_agent.reply.call_args.kwargs["conversation_summary"] is None
    assert "\nAyan: Certo." in output


@patch("service.agent.agent_session_service.ConversationSummaryService")
@patch("service.agent.agent_session_service.AgentService")
def test_clear_command_discards_the_conversation_summary(mock_agent, mock_summary):
    mock_summary.compact = AsyncMock(side_effect=lambda history, summary: {
        "success": True, "data": CompactedConversation(summary="Resumo.", messages=history),
    })
    mock_agent.reply = AsyncMock(return_value=_ok("Certo."))

    run_chat(_scripted_input("Olá", "/limpar", "Outra coisa"), lambda _: None, asyncio.run, CONTEXT)

    assert mock_summary.compact.call_args_list[0].args[1] is None
    assert mock_summary.compact.call_args_list[1].args[1] is None


@patch("cli.chat_cli.CredentialsService.validate_key", new_callable=AsyncMock)
@patch("service.credentials_service.settings_gateway")
def test_serpapi_step_is_skipped_with_enter(mock_settings, mock_credentials):
    mock_settings.get_serpapi_api_key.return_value = None

    configure_serpapi(asyncio.run, read_secret=lambda _: "", write=lambda _: None)

    mock_credentials.assert_not_awaited()
    mock_settings.save_serpapi_api_key.assert_not_called()


@patch("cli.chat_cli.CredentialsService.validate_key", new_callable=AsyncMock)
@patch("service.credentials_service.settings_gateway")
def test_serpapi_key_is_saved_only_after_serpapi_accepts_it(mock_settings, mock_credentials):
    mock_settings.get_serpapi_api_key.return_value = None
    mock_credentials.side_effect = [
        {"success": False, "error": "invalid_key"},
        {"success": True, "data": "chave-boa"},
    ]
    output: list[str] = []

    configure_serpapi(asyncio.run, read_secret=_scripted_input("chave-errada", "chave-boa"), write=output.append)

    mock_settings.save_serpapi_api_key.assert_called_once_with("chave-boa")
    assert any("rejeitou" in line for line in output)


@patch("cli.chat_cli.CredentialsService.validate_key", new_callable=AsyncMock)
@patch("service.credentials_service.settings_gateway")
def test_serpapi_step_gives_up_when_serpapi_cannot_be_reached(mock_settings, mock_credentials):
    mock_settings.get_serpapi_api_key.return_value = None
    mock_credentials.return_value = {"success": False, "error": "serpapi_unavailable", "detail": "falha de rede (ConnectError)"}
    read_secret = MagicMock(return_value="uma-chave")

    configure_serpapi(asyncio.run, read_secret=read_secret, write=lambda _: None)

    read_secret.assert_called_once()
    mock_settings.save_serpapi_api_key.assert_not_called()


@patch("service.agent.agent_session_service.AgentService")
def test_tool_displays_are_printed_untouched_before_the_short_reply(mock_service):
    shown = "[camiseta] branca\n\nNome: A\nSite: B\nLink: https://x.example"
    mock_service.reply = AsyncMock(return_value={
        "success": True, "data": AgentReply(reply="Queres mais?", events=["Usei outfit.x"], displays=[shown]),
    })
    output: list[str] = []

    run_chat(_scripted_input("olha esta foto"), output.append, asyncio.run, CONTEXT)

    assert output.index(f"\n{shown}") > output.index("  · Usei outfit.x")
    assert output.index("\nAyan: Queres mais?") > output.index(f"\n{shown}")


@patch("service.agent.agent_session_service.AgentService")
def test_no_empty_ayan_line_when_the_model_adds_nothing_after_a_display(mock_service):
    mock_service.reply = AsyncMock(return_value={
        "success": True, "data": AgentReply(reply="  ", displays=["resultado"]),
    })
    output: list[str] = []

    run_chat(_scripted_input("olha esta foto"), output.append, asyncio.run, CONTEXT)

    assert "\nresultado" in output
    assert not any(line.startswith("\nAyan:") for line in output)


@patch("service.agent.agent_session_service.AgentService")
def test_what_was_displayed_is_part_of_the_history_for_follow_up_questions(mock_service):
    mock_service.reply = AsyncMock(side_effect=[
        {"success": True, "data": AgentReply(reply="Queres mais?", displays=["Nome: A\nSite: B"])},
        _ok("Claro."),
    ])

    run_chat(_scripted_input("olha esta foto", "e o primeiro?"), lambda _: None, asyncio.run, CONTEXT)

    second_call = mock_service.reply.call_args_list[1].args[0]
    assert second_call[1].role == "assistant"
    assert second_call[1].content == "Nome: A\nSite: B\n\nQueres mais?"
