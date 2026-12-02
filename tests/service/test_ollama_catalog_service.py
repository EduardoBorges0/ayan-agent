from unittest.mock import AsyncMock

import pytest

from data.gateway.ollama_model_gateway import OllamaUnavailableError
from data.gateway.ollama_registry_gateway import RegistryUnavailableError
from data.model.ollama_model import Gpu, Hardware, Pull
from service import ollama_catalog_service
from service.ollama_catalog_service import GIB, OllamaCatalogService, estimate_fit

# A máquina onde isto foi medido: RTX 4050 (6 GB) e 16 GB de RAM.
LAPTOP = Hardware(
    gpus=[Gpu(name="RTX 4050", vram_total=6 * GIB, vram_free=int(4.6 * GIB))],
    ram_total=16 * GIB,
    ram_available=8 * GIB,
    cpu_name="i7",
    cpu_threads=16,
)
NO_GPU = LAPTOP.model_copy(update={"gpus": []})


@pytest.fixture(autouse=True)
def ollama_running(monkeypatch):
    ensure = AsyncMock(return_value={"success": True, "data": {}})
    monkeypatch.setattr(ollama_catalog_service.OllamaRuntimeService, "ensure_running", ensure)
    return ensure


def test_small_model_runs_only_on_the_gpu():
    fit = estimate_fit(int(3.2 * GIB), LAPTOP)

    assert (fit.kind, fit.ram_bytes, fit.gpu_percent, fit.speed) == ("gpu", 0, 100, "fast")


def test_model_bigger_than_vram_splits_between_gpu_and_ram_like_ollama_does():
    # Medido: qwen3.5:9b ficou com 3,4 GB na GPU e 2,8 GB na RAM.
    fit = estimate_fit(int(6.1 * GIB), LAPTOP)

    assert fit.kind == "hybrid"
    assert fit.gpu_bytes / GIB == pytest.approx(3.4, abs=0.05)
    assert fit.ram_bytes / GIB == pytest.approx(2.7, abs=0.05)
    assert fit.ram_percent == 17
    assert fit.speed == "slow"  # menos de 70% na GPU


def test_mostly_on_gpu_is_medium_speed():
    assert estimate_fit(int(4.4 * GIB), LAPTOP).speed == "medium"


def test_without_gpu_it_runs_on_cpu_and_ram():
    fit = estimate_fit(5 * GIB, NO_GPU)

    assert (fit.kind, fit.gpu_bytes, fit.ram_percent, fit.speed) == ("cpu", 0, 31, "slow")


def test_model_beyond_the_ram_left_for_models_does_not_fit():
    assert estimate_fit(20 * GIB, LAPTOP).kind == "too_big"


def test_fits_the_machine_but_warns_when_free_ram_is_short_now():
    busy = LAPTOP.model_copy(update={"ram_available": int(2 * GIB)})

    fit = estimate_fit(int(6.1 * GIB), busy)

    assert fit.kind == "hybrid"
    assert fit.tight is True
    assert estimate_fit(int(3.2 * GIB), busy).tight is False


@pytest.fixture
def ollama(monkeypatch):
    gateway = ollama_catalog_service.OllamaModelGateway
    monkeypatch.setattr(gateway, "list_installed", AsyncMock(return_value=[
        {"name": "qwen3.5:4b", "size": int(3.2 * GIB), "parameter_size": "4.7B", "quantization": "Q4_K_M"},
        {"name": "nomic-embed-text:latest", "size": GIB // 4, "parameter_size": None, "quantization": None},
    ]))
    monkeypatch.setattr(gateway, "capabilities", AsyncMock(return_value=["completion", "tools"]))
    monkeypatch.setattr(ollama_catalog_service, "_read_hardware", AsyncMock(return_value=LAPTOP))
    monkeypatch.setattr(ollama_catalog_service, "_download_sizes", {})
    sizes = {
        "llama3.2:3b": int(1.9 * GIB), "qwen3:4b": int(2.3 * GIB), "qwen3.5:4b": int(3.1 * GIB),
        "qwen2.5:7b": int(4.4 * GIB), "llama3.1:8b": int(4.6 * GIB), "qwen3:8b": int(4.9 * GIB),
        "qwen3.5:9b": int(6.1 * GIB), "mistral-nemo:12b": int(6.6 * GIB), "qwen3:14b": int(8.6 * GIB),
        "qwen3:30b": int(17.3 * GIB),
    }
    registry = AsyncMock(side_effect=lambda name: sizes[name])
    monkeypatch.setattr(ollama_catalog_service.OllamaRegistryGateway, "download_size", registry)
    return registry


@pytest.mark.asyncio
async def test_catalog_lists_installed_models_with_tools_and_fit_and_hides_embeddings(ollama):
    result = await OllamaCatalogService.catalog("http://localhost:11434")

    installed = result["data"]["installed"]
    assert [model["name"] for model in installed] == ["qwen3.5:4b"]
    assert installed[0]["tools"] is True
    assert installed[0]["fit"].kind == "gpu"


@pytest.mark.asyncio
async def test_downloaded_models_go_from_gpu_only_downwards(ollama, monkeypatch):
    # O Ollama devolve-os pela ordem em que foram baixados; a lista tem de ir da GPU para baixo.
    monkeypatch.setattr(ollama_catalog_service.OllamaModelGateway, "list_installed", AsyncMock(return_value=[
        {"name": name, "size": int(gib * GIB), "parameter_size": None, "quantization": None}
        for name, gib in [
            ("qwen3.5:9b", 6.1), ("gigante:70b", 40), ("qwen2.5-coder:7b", 4.4),
            ("llama3.2:3b", 1.9), ("qwen3.5:4b", 3.2),
        ]
    ]))

    result = await OllamaCatalogService.catalog("http://localhost:11434")

    installed = result["data"]["installed"]
    assert [(model["name"], model["fit"].kind) for model in installed] == [
        ("qwen3.5:4b", "gpu"),
        ("llama3.2:3b", "gpu"),
        ("qwen2.5-coder:7b", "hybrid"),
        ("qwen3.5:9b", "hybrid"),
        ("gigante:70b", "too_big"),
    ]


@pytest.mark.asyncio
async def test_recommends_at_most_five_not_installed_models_best_fit_first(ollama):
    result = await OllamaCatalogService.catalog("http://localhost:11434")

    recommended = result["data"]["recommended"]
    assert [model["name"] for model in recommended] == [
        "qwen3:4b", "llama3.2:3b", "qwen2.5:7b", "llama3.1:8b", "qwen3:8b",
    ]
    assert "qwen3.5:4b" not in [model["name"] for model in recommended]
    assert [model["fit"].kind for model in recommended] == ["gpu", "gpu", "hybrid", "hybrid", "hybrid"]


@pytest.mark.asyncio
async def test_never_recommends_a_model_that_does_not_fit(ollama, monkeypatch):
    tiny = LAPTOP.model_copy(update={"gpus": [], "ram_total": 8 * GIB})
    monkeypatch.setattr(ollama_catalog_service, "_read_hardware", AsyncMock(return_value=tiny))

    result = await OllamaCatalogService.catalog("http://localhost:11434")

    # Sem GPU e 8 GB de RAM sobram 6 GB para modelos: qwen3.5:9b (6,1 GB) e maiores ficam de fora,
    # e o que cabe vem do mais leve para o mais pesado.
    names = [model["name"] for model in result["data"]["recommended"]]
    assert names == ["llama3.2:3b", "qwen3:4b", "qwen2.5:7b", "llama3.1:8b", "qwen3:8b"]
    assert all(model["fit"].kind == "cpu" for model in result["data"]["recommended"])


@pytest.mark.asyncio
async def test_recommendation_carries_an_ongoing_download(ollama, monkeypatch):
    pull = Pull(model="qwen3:4b", status="downloading", completed=GIB, total=2 * GIB)
    monkeypatch.setattr(ollama_catalog_service.OllamaPullService, "_pulls", {"qwen3:4b": pull})

    result = await OllamaCatalogService.catalog("http://localhost:11434")

    assert result["data"]["recommended"][0]["pull"] == pull


@pytest.mark.asyncio
async def test_without_the_registry_there_are_no_recommendations_but_installed_models_still_show(ollama):
    ollama.side_effect = RegistryUnavailableError("ConnectError")

    result = await OllamaCatalogService.catalog("http://localhost:11434")

    assert result["data"]["registry_available"] is False
    assert result["data"]["recommended"] == []
    assert len(result["data"]["installed"]) == 1


@pytest.mark.asyncio
async def test_reports_ollama_not_running(ollama, monkeypatch):
    monkeypatch.setattr(
        ollama_catalog_service.OllamaModelGateway, "list_installed", AsyncMock(side_effect=OllamaUnavailableError())
    )

    assert await OllamaCatalogService.catalog("http://localhost:11434") == {
        "success": False, "error": "ollama_unavailable",
    }


@pytest.mark.asyncio
async def test_remote_ollama_has_no_local_hardware_estimate(monkeypatch):
    gateway = ollama_catalog_service.OllamaModelGateway
    monkeypatch.setattr(gateway, "list_installed", AsyncMock(return_value=[]))
    monkeypatch.setattr(ollama_catalog_service.OllamaRegistryGateway, "download_size", AsyncMock(return_value=GIB))
    monkeypatch.setattr(ollama_catalog_service, "_download_sizes", {})
    gpus = AsyncMock()
    monkeypatch.setattr(ollama_catalog_service.hardware_gateway, "list_gpus", gpus)

    result = await OllamaCatalogService.catalog("http://192.168.1.50:11434")

    assert result["data"]["hardware"] is None
    assert all(model["fit"] is None for model in result["data"]["recommended"])
    gpus.assert_not_called()


@pytest.mark.asyncio
async def test_catalog_starts_ollama_first_and_explains_when_it_is_not_installed(ollama, ollama_running):
    ollama_running.return_value = {"success": False, "error": "ollama_not_installed"}

    result = await OllamaCatalogService.catalog("http://localhost:11434")

    assert result == {"success": False, "error": "ollama_not_installed"}
    ollama_running.assert_awaited_once_with("http://localhost:11434")


def test_only_listed_models_can_be_downloaded():
    assert OllamaCatalogService.start_pull("qualquer-coisa:latest", None) == {
        "success": False, "error": "model_not_offered",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_name", ["NVIDIA RTX 4050", "AMD Radeon RX 7600", "Intel Arc A770"])
async def test_free_vram_matches_task_manager_and_ollamas_share_is_reported_apart(monkeypatch, gpu_name):
    # Medido: nvidia-smi 0,26 GB livres com o qwen3.5:9b do Ollama a ocupar 3,19 GB.
    gateway = ollama_catalog_service.hardware_gateway
    monkeypatch.setattr(gateway, "list_gpus", lambda: [
        Gpu(name=gpu_name, vram_total=6 * GIB, vram_free=int(0.26 * GIB)),
    ])
    monkeypatch.setattr(gateway, "read_memory", lambda: (16 * GIB, 8 * GIB))
    monkeypatch.setattr(gateway, "read_cpu", lambda: ("i7", 16))
    monkeypatch.setattr(
        ollama_catalog_service.OllamaModelGateway, "loaded_vram", AsyncMock(return_value=int(3.19 * GIB))
    )

    hardware = await ollama_catalog_service._read_hardware("http://localhost:11434")

    gpu = hardware.gpus[0]
    assert gpu.name == gpu_name
    assert gpu.vram_free == int(0.26 * GIB)  # o mesmo que o Gestor de Tarefas mostra
    assert gpu.vram_ollama == int(3.19 * GIB)
    # Para a estimativa conta: o Ollama liberta essa VRAM ao trocar de modelo.
    assert estimate_fit(int(1.9 * GIB), hardware).kind == "gpu"
