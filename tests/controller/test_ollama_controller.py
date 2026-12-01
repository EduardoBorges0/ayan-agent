from unittest.mock import MagicMock

import pytest

from data.model.ollama_model import Pull
from service.ollama_catalog_service import OllamaCatalogService
from service.ollama_pull_service import OllamaPullService


@pytest.fixture
def pulls(monkeypatch):
    monkeypatch.setattr(OllamaPullService, "_pulls", {})
    start = MagicMock(side_effect=lambda url, model, size=None: Pull(
        model=model, status="downloading", completed=0, total=size or 0,
    ))
    monkeypatch.setattr(OllamaPullService, "start", start)
    return start


def test_starts_downloading_a_listed_model(client, pulls):
    response = client.post("/api/v1/setup/ollama/pulls", json={"model": "qwen3:4b"})

    assert response.status_code == 202
    assert response.json()["status"] == "downloading"
    assert pulls.call_args.args[:2] == ("http://localhost:11434", "qwen3:4b")


def test_download_really_runs_through_the_route(client, monkeypatch):
    # Sem mocks no serviço: apanhou uma rota "def" que corria numa thread sem event loop
    # (500 no primeiro pedido e um "a descarregar" fantasma que nunca avançava).
    monkeypatch.setattr(OllamaPullService, "_pulls", {})
    monkeypatch.setattr(OllamaPullService, "_tasks", {})

    async def pull(_base_url, _name):
        yield {"status": "pulling a", "digest": "a", "total": 10, "completed": 10}
        yield {"status": "success"}

    monkeypatch.setattr("service.ollama_pull_service.OllamaModelGateway.pull", pull)

    response = client.post("/api/v1/setup/ollama/pulls", json={"model": "qwen3:4b"})

    assert response.status_code == 202
    for _ in range(50):
        pulls = client.get("/api/v1/setup/ollama/pulls").json()["pulls"]
        if pulls[0]["status"] != "downloading":
            break
    assert pulls == [{"model": "qwen3:4b", "status": "done", "completed": 10, "total": 10, "error": None}]


def test_refuses_to_download_a_model_outside_the_list(client, pulls):
    response = client.post("/api/v1/setup/ollama/pulls", json={"model": "outro:latest"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "model_not_offered"
    pulls.assert_not_called()


@pytest.mark.parametrize("model", ["../etc", "Qwen3:4b", "a b", "x" * 200, ""])
def test_rejects_malformed_model_names(client, pulls, model):
    response = client.post("/api/v1/setup/ollama/pulls", json={"model": model})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_input"
    pulls.assert_not_called()


def test_lists_download_progress(client, monkeypatch):
    pull = Pull(model="qwen3:4b", status="downloading", completed=5, total=10)
    monkeypatch.setattr(OllamaPullService, "_pulls", {"qwen3:4b": pull})

    response = client.get("/api/v1/setup/ollama/pulls")

    assert response.json() == {"pulls": [pull.model_dump()]}


def test_catalog_reports_ollama_not_running(client, monkeypatch):
    async def down(_url):
        return {"success": False, "error": "ollama_unavailable"}

    monkeypatch.setattr(OllamaCatalogService, "catalog", down)

    response = client.post("/api/v1/setup/ollama/catalog", json={})

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "ollama_unavailable"
