import asyncio

import pytest

from data.gateway.ollama_model_gateway import OllamaUnavailableError
from service import ollama_pull_service
from service.ollama_pull_service import OllamaPullService


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(OllamaPullService, "_pulls", {})
    monkeypatch.setattr(OllamaPullService, "_tasks", {})


def _fake_pull(lines, gate: asyncio.Event | None = None):
    async def pull(_base_url, _name):
        for line in lines:
            if gate is not None and line.get("status") == "success":
                await gate.wait()
            if isinstance(line, Exception):
                raise line
            yield line

    return pull


async def _finish(model: str) -> None:
    task = OllamaPullService._tasks.get(model)
    if task is not None:
        await task


@pytest.mark.asyncio
async def test_adds_up_progress_across_layers_and_finishes(monkeypatch):
    gate = asyncio.Event()
    monkeypatch.setattr(ollama_pull_service.OllamaModelGateway, "pull", _fake_pull([
        {"status": "pulling manifest"},
        {"status": "pulling a", "digest": "a", "total": 100, "completed": 40},
        {"status": "pulling b", "digest": "b", "total": 50, "completed": 50},
        {"status": "success"},
    ], gate))

    started = OllamaPullService.start("http://localhost:11434", "qwen3:4b", expected_size=150)
    assert started.status == "downloading"
    while OllamaPullService.get("qwen3:4b").completed < 90:
        await asyncio.sleep(0)

    assert OllamaPullService.get("qwen3:4b").model_dump() == {
        "model": "qwen3:4b", "status": "downloading", "completed": 90, "total": 150, "error": None,
    }
    gate.set()
    await _finish("qwen3:4b")
    assert OllamaPullService.get("qwen3:4b").status == "done"
    assert OllamaPullService.get("qwen3:4b").completed == 150


@pytest.mark.asyncio
async def test_error_line_from_ollama_marks_the_download_failed(monkeypatch):
    monkeypatch.setattr(ollama_pull_service.OllamaModelGateway, "pull", _fake_pull([
        {"status": "pulling manifest"},
        {"error": "pull model manifest: file does not exist"},
    ]))

    OllamaPullService.start("http://localhost:11434", "qwen3:4b")
    await _finish("qwen3:4b")

    assert OllamaPullService.get("qwen3:4b").status == "error"
    assert OllamaPullService.get("qwen3:4b").error == "pull_failed"


@pytest.mark.asyncio
async def test_ollama_going_away_mid_download_marks_it_failed(monkeypatch):
    monkeypatch.setattr(ollama_pull_service.OllamaModelGateway, "pull", _fake_pull([
        {"status": "pulling a", "digest": "a", "total": 100, "completed": 10},
        OllamaUnavailableError("ReadError"),
    ]))

    OllamaPullService.start("http://localhost:11434", "qwen3:4b")
    await _finish("qwen3:4b")

    assert OllamaPullService.get("qwen3:4b").status == "error"


@pytest.mark.asyncio
async def test_a_second_request_for_the_same_model_does_not_start_another_download(monkeypatch):
    gate = asyncio.Event()
    calls = []

    async def pull(_base_url, name):
        calls.append(name)
        await gate.wait()
        yield {"status": "success"}

    monkeypatch.setattr(ollama_pull_service.OllamaModelGateway, "pull", pull)

    first = OllamaPullService.start("http://localhost:11434", "qwen3:4b")
    second = OllamaPullService.start("http://localhost:11434", "qwen3:4b")
    await asyncio.sleep(0)

    assert second is first
    assert calls == ["qwen3:4b"]
    gate.set()
    await _finish("qwen3:4b")
