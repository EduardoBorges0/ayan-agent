import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from data.gateway.ollama_model_gateway import OllamaUnavailableError
from service import ollama_runtime_service
from service.ollama_runtime_service import OllamaRuntimeService

URL = "http://localhost:11434"


@pytest.fixture
def server(monkeypatch):
    """Ollama falso: `up` decide se responde; arrancá-lo põe-no a responder."""
    state = {"up": False, "spawned": []}
    gateway = ollama_runtime_service.ollama_server_gateway

    async def version(_url):
        return "0.35.0" if state["up"] else None

    def spawn(executable, host, log_path):
        state["spawned"].append((executable, host, log_path.name))
        state["up"] = True

    monkeypatch.setattr(gateway, "version", version)
    monkeypatch.setattr(gateway, "spawn_server", spawn)
    monkeypatch.setattr(gateway, "find_executable", lambda: r"C:\Ollama\ollama.exe")
    monkeypatch.setattr(OllamaRuntimeService, "_started_by_ayan", False)
    monkeypatch.setattr(OllamaRuntimeService, "_lock", asyncio.Lock())
    monkeypatch.setattr(ollama_runtime_service, "_POLL_SECONDS", 0)
    return state


@pytest.mark.asyncio
async def test_does_nothing_when_ollama_is_already_running(server):
    server["up"] = True

    result = await OllamaRuntimeService.ensure_running(URL)

    assert result["success"] is True
    assert result["data"]["started_by_ayan"] is False
    assert server["spawned"] == []


@pytest.mark.asyncio
async def test_starts_an_installed_ollama_in_the_background(server):
    result = await OllamaRuntimeService.ensure_running(URL)

    assert result["success"] is True
    assert result["data"] == {
        "running": True, "version": "0.35.0", "installed": True, "local": True,
        "started_by_ayan": True, "platform": result["data"]["platform"],
    }
    assert server["spawned"] == [(r"C:\Ollama\ollama.exe", "127.0.0.1:11434", "ollama.log")]


@pytest.mark.asyncio
async def test_listens_on_the_configured_port(server):
    await OllamaRuntimeService.ensure_running("http://127.0.0.1:12345")

    assert server["spawned"][0][1] == "127.0.0.1:12345"


@pytest.mark.asyncio
async def test_two_requests_at_once_start_a_single_server(server):
    results = await asyncio.gather(*(OllamaRuntimeService.ensure_running(URL) for _ in range(3)))

    assert all(result["success"] for result in results)
    assert len(server["spawned"]) == 1


@pytest.mark.asyncio
async def test_not_installed_asks_for_installation(server, monkeypatch):
    monkeypatch.setattr(ollama_runtime_service.ollama_server_gateway, "find_executable", lambda: None)

    assert await OllamaRuntimeService.ensure_running(URL) == {"success": False, "error": "ollama_not_installed"}
    assert server["spawned"] == []


@pytest.mark.asyncio
async def test_never_starts_anything_for_an_ollama_on_another_machine(server):
    result = await OllamaRuntimeService.ensure_running("http://192.168.1.50:11434")

    assert result == {"success": False, "error": "ollama_unavailable"}
    assert server["spawned"] == []


@pytest.mark.asyncio
async def test_reports_when_ollama_does_not_come_up(server, monkeypatch):
    monkeypatch.setattr(
        ollama_runtime_service.ollama_server_gateway, "spawn_server", MagicMock()  # arranca mas nunca responde
    )
    monkeypatch.setattr(ollama_runtime_service, "START_TIMEOUT_SECONDS", 0.05)

    assert await OllamaRuntimeService.ensure_running(URL) == {"success": False, "error": "ollama_start_failed"}


@pytest.mark.asyncio
async def test_reports_when_the_executable_cannot_be_launched(server, monkeypatch):
    monkeypatch.setattr(
        ollama_runtime_service.ollama_server_gateway, "spawn_server", MagicMock(side_effect=PermissionError())
    )

    assert await OllamaRuntimeService.ensure_running(URL) == {"success": False, "error": "ollama_start_failed"}


@pytest.mark.asyncio
async def test_status_of_a_stopped_but_installed_ollama(server):
    status = await OllamaRuntimeService.status(URL)

    assert (status["running"], status["installed"], status["local"]) == (False, True, True)


@pytest.mark.asyncio
async def test_status_does_not_start_anything(server):
    await OllamaRuntimeService.status(URL)

    assert server["spawned"] == []


@pytest.mark.asyncio
async def test_warm_up_starts_ollama_and_loads_the_model(server, monkeypatch):
    preload = AsyncMock()
    monkeypatch.setattr(ollama_runtime_service.OllamaModelGateway, "preload", preload)

    await OllamaRuntimeService.warm_up(URL, "qwen3.5:4b")

    assert server["spawned"]  # arrancou o Ollama primeiro
    preload.assert_awaited_once_with(URL, "qwen3.5:4b", "30m")


@pytest.mark.asyncio
async def test_warm_up_never_raises(server, monkeypatch):
    monkeypatch.setattr(
        ollama_runtime_service.OllamaModelGateway, "preload", AsyncMock(side_effect=OllamaUnavailableError("x"))
    )

    await OllamaRuntimeService.warm_up(URL, "qwen3.5:4b")  # só regista no log


@pytest.mark.asyncio
async def test_warm_up_without_a_model_does_nothing(server):
    await OllamaRuntimeService.warm_up(URL, None)

    assert server["spawned"] == []
