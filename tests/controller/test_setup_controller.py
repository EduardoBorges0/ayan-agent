from unittest.mock import AsyncMock

import pytest

from data.gateway.api_key_gateway import ApiKeyGateway, ProviderUnavailableError
from data.gateway.openai_gateway import LLMAuthenticationError, LLMUnavailableError, OpenAIGateway
from data.model.mcp_model import McpConnection

NOT_CONFIGURED = {
    "ready": False, "provider": "openai", "model": None, "model_from_env": False,
    "ollama_url": "http://localhost:11434", "thinking": True, "openai": False, "openai_from_env": False,
    "tmdb": False, "lastfm": False, "serpapi": False,
    "tmdb_from_env": False, "lastfm_from_env": False, "serpapi_from_env": False,
}


@pytest.fixture
def openai_models(monkeypatch):
    models = AsyncMock(return_value=["gpt-test", "gpt-4o-mini", "text-embedding-3-small"])
    monkeypatch.setattr(OpenAIGateway, "list_model_ids", models)
    return models


@pytest.fixture
def tmdb(monkeypatch):
    validate = AsyncMock(return_value=True)
    monkeypatch.setattr(ApiKeyGateway, "validate_tmdb", validate)
    return validate


@pytest.fixture(autouse=True)
def no_mcp(monkeypatch):
    monkeypatch.setattr(
        "service.agent.agent_session_service.McpToolsService.connect",
        AsyncMock(return_value={"data": McpConnection()}),
    )


def test_status_reports_nothing_configured(client):
    response = client.get("/api/v1/setup")

    assert response.status_code == 200
    assert response.json() == NOT_CONFIGURED


def test_models_lists_chat_models_for_the_given_key(client, openai_models):
    response = client.post("/api/v1/setup/models", json={"key": "  sk-nova  "})

    assert response.status_code == 200
    assert response.json() == {"models": ["gpt-4o-mini", "gpt-test"]}
    openai_models.assert_awaited_once_with("sk-nova")


def test_models_without_key_or_stored_key_requires_setup(client, openai_models):
    response = client.post("/api/v1/setup/models", json={"key": ""})

    assert response.status_code == 412
    assert response.json()["error"]["code"] == "setup_required"
    openai_models.assert_not_awaited()


def test_models_reports_rejected_key_without_echoing_it(client, openai_models):
    openai_models.side_effect = LLMAuthenticationError()

    response = client.post("/api/v1/setup/models", json={"key": "sk-rejeitada"})

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "llm_auth_failed"
    assert "sk-rejeitada" not in response.text


def test_save_stores_keys_and_reports_ready(client, keyring, openai_models, tmdb):
    response = client.put("/api/v1/setup", json={"openai": "sk-nova", "model": "gpt-test", "tmdb": " tmdb-chave "})

    assert response.status_code == 200
    assert response.json() == {**NOT_CONFIGURED, "ready": True, "model": "gpt-test", "openai": True, "tmdb": True}
    assert keyring.get_password("ayan", "openai_api_key") == "sk-nova"
    assert keyring.get_password("ayan", "tmdb_api_key") == "tmdb-chave"
    assert client.get("/api/v1/setup").json()["ready"] is True


def test_save_rejects_model_missing_from_account(client, keyring, openai_models):
    response = client.put("/api/v1/setup", json={"openai": "sk-nova", "model": "gpt-inexistente"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_model"
    assert keyring.values == {}


def test_save_requires_a_model(client, openai_models):
    response = client.put("/api/v1/setup", json={"openai": "sk-nova"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "model_required"


@pytest.mark.parametrize(("validation", "status", "code"), [
    (AsyncMock(return_value=False), 422, "invalid_key"),
    (AsyncMock(side_effect=ProviderUnavailableError("falha de rede")), 502, "tmdb_unavailable"),
])
def test_save_names_the_provider_whose_key_failed(client, keyring, monkeypatch, openai_models, validation, status, code):
    monkeypatch.setattr(ApiKeyGateway, "validate_tmdb", validation)

    response = client.put("/api/v1/setup", json={"openai": "sk-nova", "model": "gpt-test", "tmdb": "tmdb-errada"})

    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["provider"] == "tmdb"
    assert "tmdb-errada" not in response.text
    assert keyring.values == {}


@pytest.mark.parametrize("body", [{"desconhecido": "x"}, {"openai": "k" * 2049}, {"model": 4}])
def test_save_rejects_unknown_fields_and_invalid_values(client, openai_models, body):
    response = client.put("/api/v1/setup", json=body)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_input"
    assert "k" * 100 not in response.text
    openai_models.assert_not_awaited()


@pytest.fixture
def ollama_models(monkeypatch):
    models = AsyncMock(return_value=["llama3.1:8b", "nomic-embed-text", "qwen2.5:7b"])
    monkeypatch.setattr(OpenAIGateway, "list_ollama_model_ids", models)
    return models


def test_models_lists_local_ollama_models_without_embeddings(client, ollama_models, openai_models):
    response = client.post(
        "/api/v1/setup/models", json={"provider": "ollama", "ollama_url": " http://127.0.0.1:11434/v1/ "}
    )

    assert response.status_code == 200
    assert response.json() == {"models": ["llama3.1:8b", "qwen2.5:7b"]}
    ollama_models.assert_awaited_once_with("http://127.0.0.1:11434")
    openai_models.assert_not_awaited()


def test_models_reports_ollama_not_running(client, ollama_models):
    ollama_models.side_effect = LLMUnavailableError("APIConnectionError: Connection error.")

    response = client.post("/api/v1/setup/models", json={"provider": "ollama"})

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "ollama_unavailable"


@pytest.mark.parametrize("url", ["ftp://host:11434", "localhost:11434", "http://"])
def test_models_rejects_invalid_ollama_url(client, ollama_models, url):
    response = client.post("/api/v1/setup/models", json={"provider": "ollama", "ollama_url": url})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_ollama_url"
    ollama_models.assert_not_awaited()


def test_save_with_ollama_is_ready_without_an_openai_key(client, keyring, ollama_models, openai_models):
    response = client.put(
        "/api/v1/setup",
        json={"provider": "ollama", "ollama_url": "http://127.0.0.1:11434", "model": "llama3.1:8b"},
    )

    assert response.status_code == 200
    assert response.json() == {
        **NOT_CONFIGURED,
        "ready": True,
        "provider": "ollama",
        "model": "llama3.1:8b",
        "ollama_url": "http://127.0.0.1:11434",
    }
    assert keyring.values == {}
    openai_models.assert_not_awaited()


def test_switching_back_to_openai_keeps_the_ollama_choice_saved(client, keyring, ollama_models, openai_models):
    client.put("/api/v1/setup", json={"provider": "ollama", "model": "qwen2.5:7b"})

    response = client.put("/api/v1/setup", json={"provider": "openai", "openai": "sk-nova", "model": "gpt-test"})

    assert response.json()["provider"] == "openai"
    assert response.json()["model"] == "gpt-test"
    reverted = client.put("/api/v1/setup", json={"provider": "ollama"})
    assert reverted.status_code == 200
    assert reverted.json()["model"] == "qwen2.5:7b"


def test_save_rejects_ollama_model_that_is_not_installed(client, keyring, ollama_models):
    response = client.put("/api/v1/setup", json={"provider": "ollama", "model": "mistral:latest"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_model"


def test_save_turns_reasoning_on_and_reports_it(client, keyring, ollama_models):
    response = client.put("/api/v1/setup", json={"provider": "ollama", "model": "qwen2.5:7b", "thinking": True})

    assert response.status_code == 200
    assert response.json()["thinking"] is True
    assert client.get("/api/v1/setup").json()["thinking"] is True


def test_thinking_must_be_a_real_boolean(client, ollama_models):
    response = client.put("/api/v1/setup", json={"provider": "ollama", "model": "qwen2.5:7b", "thinking": "sim"})

    assert response.status_code == 422
