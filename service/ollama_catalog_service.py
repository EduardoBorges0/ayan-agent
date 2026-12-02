import asyncio
from urllib.parse import urlsplit

from data.gateway import hardware_gateway
from data.gateway.ollama_model_gateway import OllamaModelGateway, OllamaUnavailableError
from data.gateway.ollama_registry_gateway import OllamaRegistryGateway, RegistryUnavailableError
from data.model.ollama_model import Fit, Hardware
from service.credentials_service import CredentialsService
from service.ollama_pull_service import OllamaPullService
from service.ollama_runtime_service import OllamaRuntimeService
from service.setup_service import normalize_ollama_url

GIB = 1024**3
# Medido nesta app: com 4,7 GB de VRAM livre, o Ollama pôs 3,4 GB de um modelo na GPU e deixou o resto
# livre. ~1,2 GB de folga reproduz essa divisão.
VRAM_HEADROOM = int(1.2 * GIB)
# A capacidade decide-se pela RAM total, deixando 25% ao sistema: o Windows liberta memória quando é
# preciso, por isso a RAM "disponível" num dado momento não diz se o modelo cabe. Serve só para avisar.
RAM_SYSTEM_SHARE = 0.25
RAM_HEADROOM = int(1.5 * GIB)
MAX_RECOMMENDED = 5

# Modelos da biblioteca do Ollama com suporte a ferramentas (o Ayan precisa delas para filmes, música
# e looks), do mais leve ao mais pesado. Os tamanhos vêm do registo, não desta lista.
CANDIDATES = (
    "llama3.2:3b",
    "qwen3:4b",
    "qwen3.5:4b",
    "qwen2.5:7b",
    "llama3.1:8b",
    "qwen3:8b",
    "qwen3.5:9b",
    "mistral-nemo:12b",
    "qwen3:14b",
    "qwen3:30b",
)

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_download_sizes: dict[str, int | None] = {}


def estimate_fit(size: int, hardware: Hardware) -> Fit:
    """Onde o modelo fica: só GPU, GPU + parte na RAM, só CPU/RAM, ou não cabe.

    O Ollama carrega o modelo por camadas: enche a VRAM livre e o que sobra vai para a RAM.
    O tamanho em memória fica muito perto do tamanho do ficheiro (medido: 0,92 a 0,95 com contexto 4096).
    """
    # Livre agora + a que o Ollama ocupa (liberta-a ao carregar outro modelo).
    vram = max(0, sum(gpu.vram_free + gpu.vram_ollama for gpu in hardware.gpus) - VRAM_HEADROOM)
    ram = int(hardware.ram_total * (1 - RAM_SYSTEM_SHARE))
    free_now = max(0, hardware.ram_available - RAM_HEADROOM)

    def fit(kind: str, gpu_bytes: int, ram_bytes: int, speed: str | None) -> Fit:
        return Fit(
            kind=kind,
            gpu_bytes=gpu_bytes,
            ram_bytes=ram_bytes,
            gpu_percent=round(100 * gpu_bytes / size) if size else 0,
            ram_percent=round(100 * ram_bytes / hardware.ram_total) if hardware.ram_total else 0,
            speed=speed,
            tight=ram_bytes > free_now,
        )

    if vram and size <= vram:
        return fit("gpu", size, 0, "fast")
    if vram and size - vram <= ram:
        on_gpu = vram / size
        return fit("hybrid", vram, size - vram, "medium" if on_gpu >= 0.7 else "slow")
    if not vram and size <= ram:
        return fit("cpu", 0, size, "slow")
    return fit("too_big", 0, 0, None)


def _rank(size: int, fit: Fit | None) -> tuple:
    """Do que cabe na GPU para baixo: só GPU (o maior primeiro: melhor qualidade), GPU + RAM com menos RAM
    primeiro, só CPU do mais leve para o mais pesado, e por fim o que não cabe ou não tem estimativa."""
    if fit is None:
        return (4, size)
    if fit.kind == "gpu":
        return (0, -size)
    if fit.kind == "hybrid":
        return (1, fit.ram_bytes)
    if fit.kind == "cpu":
        return (2, size)
    return (3, size)


async def _read_hardware(base_url: str) -> Hardware | None:
    if urlsplit(base_url).hostname not in _LOCAL_HOSTS:
        return None  # o Ollama corre noutra máquina: o hardware daqui não diz nada sobre ela
    gpus, (ram_total, ram_available), (cpu_name, cpu_threads), loaded = await asyncio.gather(
        asyncio.to_thread(hardware_gateway.list_gpus),
        asyncio.to_thread(hardware_gateway.read_memory),
        asyncio.to_thread(hardware_gateway.read_cpu),
        OllamaModelGateway.loaded_vram(base_url),
    )
    if len(gpus) == 1 and loaded:
        # /api/ps agrega o valor por modelo e não indica em que adaptador foi alocado.
        # Não se soma ao "livre" (o utilizador compara com o Gestor de Tarefas): fica à parte, e a
        # estimativa conta-a porque o Ollama liberta essa VRAM ao trocar de modelo.
        used = min(loaded, gpus[0].vram_total - gpus[0].vram_free)
        gpus[0] = gpus[0].model_copy(update={"vram_ollama": max(0, used)})
    return Hardware(
        gpus=gpus, ram_total=ram_total, ram_available=ram_available, cpu_name=cpu_name, cpu_threads=cpu_threads
    )


async def _download_size(name: str) -> int | None:
    if name not in _download_sizes:
        _download_sizes[name] = await OllamaRegistryGateway.download_size(name)
    return _download_sizes[name]


class OllamaCatalogService:
    @staticmethod
    async def status(ollama_url: str | None) -> dict:
        url = normalize_ollama_url(ollama_url or CredentialsService.get_ollama_url())
        if url is None:
            return {"success": False, "error": "invalid_ollama_url"}
        return {"success": True, "data": await OllamaRuntimeService.status(url)}

    @staticmethod
    async def start(ollama_url: str | None) -> dict:
        url = normalize_ollama_url(ollama_url or CredentialsService.get_ollama_url())
        if url is None:
            return {"success": False, "error": "invalid_ollama_url"}
        return await OllamaRuntimeService.ensure_running(url)

    @staticmethod
    def start_pull(model: str, ollama_url: str | None) -> dict:
        # Só modelos da lista: o endpoint não serve para mandar o Ollama descarregar qualquer coisa.
        if model not in CANDIDATES:
            return {"success": False, "error": "model_not_offered"}
        url = normalize_ollama_url(ollama_url or CredentialsService.get_ollama_url())
        if url is None:
            return {"success": False, "error": "invalid_ollama_url"}
        return {"success": True, "data": OllamaPullService.start(url, model, _download_sizes.get(model))}

    @staticmethod
    def pulls() -> dict:
        return {"success": True, "data": OllamaPullService.all()}

    @staticmethod
    async def catalog(ollama_url: str | None) -> dict:
        url = normalize_ollama_url(ollama_url or CredentialsService.get_ollama_url())
        if url is None:
            return {"success": False, "error": "invalid_ollama_url"}
        running = await OllamaRuntimeService.ensure_running(url)
        if not running["success"]:
            return running
        try:
            installed = await OllamaModelGateway.list_installed(url)
        except OllamaUnavailableError:
            return {"success": False, "error": "ollama_unavailable"}
        installed = [model for model in installed if "embed" not in model["name"]]

        hardware, capabilities = await asyncio.gather(
            _read_hardware(url),
            asyncio.gather(*(OllamaModelGateway.capabilities(url, model["name"]) for model in installed)),
        )

        def fit_for(size: int) -> Fit | None:
            return estimate_fit(size, hardware) if hardware and size else None

        installed_names = {model["name"] for model in installed}
        offered = [name for name in CANDIDATES if name not in installed_names]
        registry_available = True
        try:
            sizes = await asyncio.gather(*(_download_size(name) for name in offered))
        except RegistryUnavailableError:
            registry_available, sizes = False, []
        candidates = []
        for name, size in zip(offered, sizes):
            if not size:
                continue  # não existe no registo
            fit = fit_for(size)
            if fit is not None and fit.kind == "too_big":
                continue  # não vale a pena sugerir o que não cabe
            candidates.append((name, size, fit))
        candidates.sort(key=lambda item: _rank(item[1], item[2]))
        local_models = sorted(
            (
                {
                    **model,
                    "tools": None if caps is None else "tools" in caps,
                    "thinking": None if caps is None else "thinking" in caps,
                    "fit": fit_for(model["size"]),
                }
                for model, caps in zip(installed, capabilities)
            ),
            key=lambda model: _rank(model["size"], model["fit"]),
        )

        return {
            "success": True,
            "data": {
                "hardware": hardware,
                "installed": local_models,
                "recommended": [
                    {"name": name, "size": size, "fit": fit, "pull": OllamaPullService.get(name)}
                    for name, size, fit in candidates[:MAX_RECOMMENDED]
                ],
                "registry_available": registry_available,
            },
        }
