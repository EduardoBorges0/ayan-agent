import subprocess
from unittest.mock import MagicMock

import httpx
import pytest

from data.gateway import hardware_gateway, ollama_server_gateway
from data.gateway.ollama_model_gateway import OllamaModelGateway, OllamaUnavailableError
from data.gateway.ollama_registry_gateway import OllamaRegistryGateway, RegistryUnavailableError

MIB = 1024 * 1024


def test_reads_nvidia_vram_from_nvidia_smi(monkeypatch):
    run = MagicMock(return_value=MagicMock(stdout="NVIDIA GeForce RTX 4050 Laptop GPU, 6141, 4709\n"))
    monkeypatch.setattr(hardware_gateway.subprocess, "run", run)

    gpus = hardware_gateway.list_nvidia_gpus()

    assert [(gpu.name, gpu.vram_total, gpu.vram_free) for gpu in gpus] == [
        ("NVIDIA GeForce RTX 4050 Laptop GPU", 6141 * MIB, 4709 * MIB),
    ]
    assert run.call_args.kwargs["timeout"] == 5


@pytest.mark.parametrize("failure", [FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 5)])
def test_without_nvidia_smi_there_is_no_gpu(monkeypatch, failure):
    monkeypatch.setattr(hardware_gateway.subprocess, "run", MagicMock(side_effect=failure))

    assert hardware_gateway.list_nvidia_gpus() == []


def test_reads_real_memory_and_cpu_of_this_machine():
    total, available = hardware_gateway.read_memory()
    name, threads = hardware_gateway.read_cpu()

    assert 0 < available <= total
    assert name and threads >= 1


def test_finds_ollama_where_the_windows_installer_puts_it_even_off_path(monkeypatch, tmp_path):
    executable = tmp_path / "Programs" / "Ollama" / "ollama.exe"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"")
    monkeypatch.setattr(ollama_server_gateway.shutil, "which", lambda name: None)
    monkeypatch.setattr(ollama_server_gateway.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("ProgramFiles", raising=False)

    assert ollama_server_gateway.find_executable() == str(executable)


def test_without_ollama_anywhere_there_is_no_executable(monkeypatch, tmp_path):
    monkeypatch.setattr(ollama_server_gateway.shutil, "which", lambda name: None)
    monkeypatch.setattr(ollama_server_gateway.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("ProgramFiles", raising=False)

    assert ollama_server_gateway.find_executable() is None


def test_spawns_ollama_serve_hidden_with_its_host_and_a_log(monkeypatch, tmp_path):
    popen = MagicMock()
    monkeypatch.setattr(ollama_server_gateway.subprocess, "Popen", popen)

    ollama_server_gateway.spawn_server(r"C:\Ollama\ollama.exe", "127.0.0.1:11434", tmp_path / "ollama.log")

    args, kwargs = popen.call_args
    assert args[0] == [r"C:\Ollama\ollama.exe", "serve"]
    assert kwargs["env"]["OLLAMA_HOST"] == "127.0.0.1:11434"
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert (tmp_path / "ollama.log").exists()


@pytest.fixture
def ollama_http(monkeypatch):
    def install(handler):
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            "data.gateway.ollama_model_gateway.new_ollama_client",
            lambda base_url, pulling=False: httpx.AsyncClient(base_url=base_url, transport=transport),
        )

    return install


@pytest.mark.asyncio
async def test_lists_installed_models_with_size_and_details(ollama_http):
    ollama_http(lambda request: httpx.Response(200, json={"models": [{
        "name": "qwen3.5:4b", "size": 3389983735,
        "details": {"parameter_size": "4.7B", "quantization_level": "Q4_K_M"},
    }]}))

    models = await OllamaModelGateway.list_installed("http://localhost:11434")

    assert models == [{"name": "qwen3.5:4b", "size": 3389983735, "parameter_size": "4.7B", "quantization": "Q4_K_M"}]


@pytest.fixture
def server_http(monkeypatch):
    def install(handler):
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            "data.gateway.ollama_server_gateway.new_ollama_client",
            lambda base_url, pulling=False: httpx.AsyncClient(base_url=base_url, transport=transport),
        )

    return install


@pytest.mark.asyncio
async def test_version_of_a_running_server(server_http):
    server_http(lambda request: httpx.Response(200, json={"version": "0.35.0"}))

    assert await ollama_server_gateway.version("http://localhost:11434") == "0.35.0"


@pytest.mark.asyncio
async def test_version_is_none_when_nothing_listens(server_http):
    def refuse(request):
        raise httpx.ConnectError("refused")

    server_http(refuse)

    assert await ollama_server_gateway.version("http://localhost:11434") is None


@pytest.mark.asyncio
async def test_unreachable_ollama_raises(ollama_http):
    def refuse(request):
        raise httpx.ConnectError("refused")

    ollama_http(refuse)

    with pytest.raises(OllamaUnavailableError):
        await OllamaModelGateway.list_installed("http://localhost:11434")


@pytest.mark.asyncio
async def test_capabilities_come_from_the_model_itself(ollama_http):
    def show(request):
        assert request.url.path == "/api/show"
        return httpx.Response(200, json={"capabilities": ["completion", "tools", "thinking"]})

    ollama_http(show)

    assert await OllamaModelGateway.capabilities("http://localhost:11434", "qwen3.5:4b") == [
        "completion", "tools", "thinking",
    ]


@pytest.mark.asyncio
async def test_pull_streams_ollama_progress_lines(ollama_http):
    body = b'{"status":"pulling manifest"}\n{"status":"pulling a","digest":"a","total":10,"completed":5}\n'
    ollama_http(lambda request: httpx.Response(200, content=body))

    lines = [line async for line in OllamaModelGateway.pull("http://localhost:11434", "qwen3:4b")]

    assert lines[1] == {"status": "pulling a", "digest": "a", "total": 10, "completed": 5}


@pytest.fixture
def registry_http(monkeypatch):
    def install(handler):
        monkeypatch.setattr(
            "data.gateway.ollama_registry_gateway.new_registry_client",
            lambda: httpx.AsyncClient(base_url="https://registry.ollama.ai", transport=httpx.MockTransport(handler)),
        )

    return install


@pytest.mark.asyncio
async def test_download_size_is_the_sum_of_the_manifest_layers(registry_http):
    def manifest(request):
        assert request.url.path == "/v2/library/qwen3/manifests/4b"
        return httpx.Response(200, json={"layers": [{"size": 2_000}, {"size": 500}]})

    registry_http(manifest)

    assert await OllamaRegistryGateway.download_size("qwen3:4b") == 2_500


@pytest.mark.asyncio
async def test_unknown_model_in_registry_has_no_size(registry_http):
    registry_http(lambda request: httpx.Response(404))

    assert await OllamaRegistryGateway.download_size("nao-existe:1b") is None


@pytest.mark.asyncio
async def test_registry_down_raises(registry_http):
    registry_http(lambda request: httpx.Response(503))

    with pytest.raises(RegistryUnavailableError):
        await OllamaRegistryGateway.download_size("qwen3:4b")
