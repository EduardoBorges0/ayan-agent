from unittest.mock import AsyncMock, patch

import pytest

from data.gateway.openai_gateway import LLMAuthenticationError, LLMUnavailableError
from data.model.agent_model import ModelTurn
from data.model.chat_model import ChatMessage
from service.chat_service import ChatService

USER_MESSAGES = [ChatMessage(role="user", content="Olá")]


@pytest.mark.asyncio
@patch("service.chat_service.OpenAIGateway")
async def test_reply_returns_model_text_on_success(mock_gateway):
    mock_gateway.generate_turn = AsyncMock(return_value=ModelTurn(text="Olá! Em que posso ajudar?"))

    result = await ChatService.reply(USER_MESSAGES)

    assert result["success"] is True
    assert result["data"].reply == "Olá! Em que posso ajudar?"


@pytest.mark.asyncio
@patch("service.chat_service.OpenAIGateway")
async def test_reply_rejects_conversation_not_ending_with_user_message(mock_gateway):
    mock_gateway.generate_turn = AsyncMock()
    messages = USER_MESSAGES + [ChatMessage(role="assistant", content="Olá!")]

    result = await ChatService.reply(messages)

    assert result == {"success": False, "error": "last_message_not_from_user"}
    mock_gateway.generate_turn.assert_not_called()


@pytest.mark.asyncio
@patch("service.chat_service.OpenAIGateway")
async def test_reply_returns_llm_unavailable_when_gateway_fails(mock_gateway):
    mock_gateway.generate_turn = AsyncMock(side_effect=LLMUnavailableError("HTTP 429: sem quota"))

    result = await ChatService.reply(USER_MESSAGES)

    assert result == {"success": False, "error": "llm_unavailable", "detail": "HTTP 429: sem quota"}


@pytest.mark.asyncio
@patch("service.chat_service.OpenAIGateway")
async def test_reply_returns_llm_auth_failed_when_key_is_rejected(mock_gateway):
    mock_gateway.generate_turn = AsyncMock(side_effect=LLMAuthenticationError())

    result = await ChatService.reply(USER_MESSAGES)

    assert result == {"success": False, "error": "llm_auth_failed"}


@pytest.mark.asyncio
@patch("service.chat_service.OpenAIGateway")
async def test_available_models_keeps_only_chat_models_sorted(mock_gateway):
    mock_gateway.list_model_ids = AsyncMock(return_value=[
        "gpt-4o-mini", "gpt-4o", "o3", "whisper-1", "text-embedding-3-small", "dall-e-3",
        "gpt-4o-2024-08-06", "gpt-4o-audio-preview", "gpt-4o-realtime-preview", "gpt-4o-mini-tts",
        "gpt-4o-transcribe", "gpt-image-1", "gpt-4o-search-preview", "gpt-3.5-turbo-instruct",
        "omni-moderation-latest", "babbage-002",
    ])

    result = await ChatService.available_models()

    assert result == {"success": True, "data": ["gpt-4o", "gpt-4o-mini", "o3"]}


@pytest.mark.asyncio
@patch("service.chat_service.OpenAIGateway")
async def test_available_models_returns_llm_auth_failed_when_key_is_rejected(mock_gateway):
    mock_gateway.list_model_ids = AsyncMock(side_effect=LLMAuthenticationError())

    result = await ChatService.available_models()

    assert result == {"success": False, "error": "llm_auth_failed"}


@pytest.mark.asyncio
@patch("service.chat_service.OpenAIGateway")
async def test_reply_returns_empty_reply_when_model_returns_blank_text(mock_gateway):
    mock_gateway.generate_turn = AsyncMock(return_value=ModelTurn(text="   "))

    result = await ChatService.reply(USER_MESSAGES)

    assert result == {"success": False, "error": "empty_reply"}


@pytest.mark.asyncio
@patch("service.chat_service.settings_gateway")
@patch("service.chat_service.OpenAIGateway")
async def test_configure_points_the_client_at_ollama_when_it_is_the_provider(mock_gateway, mock_settings):
    mock_gateway.close = AsyncMock()
    mock_settings.get_provider.return_value = "ollama"
    mock_settings.get_ollama_model.return_value = "llama3.1:8b"
    mock_settings.get_ollama_url.return_value = "http://127.0.0.1:11434"
    mock_settings.get_thinking.return_value = False

    await ChatService.configure_from_settings()

    mock_gateway.configure.assert_called_once_with(None, "llama3.1:8b", "http://127.0.0.1:11434", thinking=False)


@pytest.mark.asyncio
@patch("service.chat_service.settings_gateway")
@patch("service.chat_service.OpenAIGateway")
async def test_configure_uses_the_openai_key_and_model_by_default(mock_gateway, mock_settings):
    mock_gateway.close = AsyncMock()
    mock_settings.get_provider.return_value = "openai"
    mock_settings.get_api_key.return_value = "sk-test"
    mock_settings.get_openai_model.return_value = "gpt-test"

    await ChatService.configure_from_settings()

    mock_gateway.configure.assert_called_once_with("sk-test", "gpt-test")
