import asyncio
from unittest.mock import AsyncMock

import pytest

from data.model.mcp_model import McpConnection
from service.session_service import SessionService


@pytest.fixture
def ready(monkeypatch):
    monkeypatch.setattr("service.session_service.SetupService.status", lambda: {"ready": True})
    monkeypatch.setattr("service.session_service.ChatService.configure_from_settings", AsyncMock())
    monkeypatch.setattr("service.session_service.CredentialsService.get_provider", lambda: "openai")
    monkeypatch.setattr(
        "service.agent.agent_session_service.McpToolsService.connect",
        AsyncMock(return_value={"data": McpConnection()}),
    )


@pytest.mark.asyncio
async def test_turn_cancelled_before_it_starts_still_reports_cancel_and_finish(ready, tmp_path):
    events = []
    service = SessionService(lambda event, **_: events.append(event))
    await service.start_session(str(tmp_path))
    try:
        assert (await service.send_message("Olá", []))["success"]
        await service.cancel_turn()
        for _ in range(10):
            if "turn_finished" in events:
                break
            await asyncio.sleep(0)

        assert events[-3:] == ["turn_started", "turn_cancelled", "turn_finished"]
        assert (await service.send_message("De novo", []))["success"]
        await service.cancel_turn()
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_with_ollama_the_turn_starts_it_first_and_explains_when_it_is_missing(ready, monkeypatch, tmp_path):
    monkeypatch.setattr("service.session_service.CredentialsService.get_provider", lambda: "ollama")
    monkeypatch.setattr("service.session_service.CredentialsService.get_ollama_url", lambda: "http://localhost:11434")
    ensure = AsyncMock(return_value={"success": False, "error": "ollama_not_installed"})
    monkeypatch.setattr("service.session_service.OllamaRuntimeService.ensure_running", ensure)
    events = []
    service = SessionService(lambda event, **fields: events.append((event, fields)))
    await service.start_session(str(tmp_path))
    try:
        assert (await service.send_message("Olá", []))["success"]
        for _ in range(20):
            if ("turn_finished", {}) in events:
                break
            await asyncio.sleep(0)

        assert ("turn_failed", {"error": "ollama_not_installed"}) in events
        assert events[-1] == ("turn_finished", {})
        ensure.assert_awaited_once_with("http://localhost:11434")
    finally:
        await service.close()
