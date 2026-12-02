from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app_router import app
from config.connections.openai_connection import OpenAIConnect
from data.gateway import settings_gateway
from data.gateway.openai_gateway import OpenAIGateway
from service.ollama_runtime_service import OllamaRuntimeService

TOKEN = "test-token-" + "x" * 32


class FakeKeyring:
    def __init__(self):
        self.values: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self.values.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self.values[(service, username)] = password


@pytest.fixture
def keyring(monkeypatch, tmp_path) -> FakeKeyring:
    fake = FakeKeyring()
    monkeypatch.setattr("data.gateway.settings_gateway.keyring", fake)
    monkeypatch.setattr("data.gateway.settings_gateway.USER_CONFIG_DIR", tmp_path)
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", "TMDB_API_KEY", "LASTFM_API_KEY", "SERPAPI_API_KEY"):
        monkeypatch.setattr(f"data.gateway.settings_gateway.{name}", None)
    monkeypatch.setattr("data.gateway.settings_gateway.PINECONE_API_KEY", "")
    monkeypatch.setattr("data.gateway.settings_gateway.PINECONE_INDEX_HOST", "")
    monkeypatch.setattr("data.gateway.settings_gateway.OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setattr("service.setup_service.OPENAI_MODEL", None)
    monkeypatch.setattr("service.setup_service._OPTIONAL", {"tmdb": None, "lastfm": None, "serpapi": None})
    return fake


@pytest.fixture
def isolated(monkeypatch, tmp_path, keyring):
    monkeypatch.setattr("config.connections.sqlite_connection.AYAN_DB_PATH", tmp_path / "ayan.db")
    monkeypatch.setattr("data.gateway.personality_gateway.PERSONALITY_PATH", tmp_path / "personality.md")
    monkeypatch.setattr("data.gateway.attachment_gateway.USER_CONFIG_DIR", tmp_path)
    for name in ("_api_key", "_model", "_client"):
        monkeypatch.setattr(OpenAIConnect, name, None)
    monkeypatch.setattr(OpenAIGateway, "generate_turn", AsyncMock(side_effect=AssertionError("OpenAI real")))
    monkeypatch.setattr(OpenAIGateway, "list_model_ids", AsyncMock(side_effect=AssertionError("OpenAI real")))
    # Nunca falar com o Ollama real nem arrancar processos nos testes.
    monkeypatch.setattr(
        OllamaRuntimeService, "ensure_running", AsyncMock(return_value={"success": True, "data": {}})
    )
    monkeypatch.setattr(OllamaRuntimeService, "warm_up", AsyncMock())
    monkeypatch.setattr("app_router.AYAN_API_TOKEN", TOKEN)
    monkeypatch.setattr("app_router.APPROVAL_TIMEOUT_SECONDS", 5)


@pytest.fixture
def open_client(isolated):
    return lambda: TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"})


@pytest.fixture
def client(open_client):
    with open_client() as client:
        yield client


@pytest.fixture
def configured(keyring):
    settings_gateway.save_api_key("sk-test")
    settings_gateway.save_model("gpt-test")
