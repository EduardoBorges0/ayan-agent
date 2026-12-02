from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

from data.model.setup_model import UrlValue

# Nome de modelo do Ollama: "familia" ou "familia:tag". Whitelist estrita: vai para URLs e para o Ollama.
ModelName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._-]{0,63}(:[a-z0-9][a-z0-9._-]{0,63})?$")]

FitKind = Literal["gpu", "hybrid", "cpu", "too_big"]
Speed = Literal["fast", "medium", "slow"]
PullStatus = Literal["downloading", "done", "error"]


class Gpu(BaseModel):
    name: str
    vram_total: int
    vram_free: int  # memória dedicada disponível, conforme a leitura do sistema ou do driver
    # Ocupada pelos modelos que o Ollama tem carregados. Não está livre, mas o Ollama liberta-a ao
    # trocar de modelo, por isso conta para saber se outro modelo cabe.
    vram_ollama: int = 0


class Hardware(BaseModel):
    gpus: list[Gpu]
    ram_total: int
    ram_available: int
    cpu_name: str
    cpu_threads: int


class Fit(BaseModel):
    """Onde o modelo fica ao carregar: estimativa a partir do tamanho e da memória livre."""

    kind: FitKind
    gpu_bytes: int
    ram_bytes: int
    gpu_percent: int  # parte do modelo na GPU
    ram_percent: int  # parte da RAM total que o modelo ocupa
    speed: Speed | None
    tight: bool  # cabe na máquina, mas agora não há RAM livre que chegue (fechar outras apps)


class LocalModel(BaseModel):
    name: str
    size: int
    parameter_size: str | None
    quantization: str | None
    tools: bool | None
    thinking: bool | None  # o modelo sabe raciocinar (e mostrar o raciocínio)
    fit: Fit | None


class Pull(BaseModel):
    model: str
    status: PullStatus
    completed: int
    total: int
    error: str | None = None


class RecommendedModel(BaseModel):
    name: str
    size: int
    fit: Fit | None
    pull: Pull | None


class OllamaCatalog(BaseModel):
    hardware: Hardware | None  # None quando o Ollama não corre nesta máquina
    installed: list[LocalModel]
    recommended: list[RecommendedModel]
    registry_available: bool


class OllamaStatus(BaseModel):
    running: bool
    version: str | None
    installed: bool  # só se sabe ao certo quando o Ollama é local
    local: bool
    started_by_ayan: bool
    platform: Literal["windows", "macos", "linux"]  # do computador do backend: decide as instruções


class CatalogRequest(BaseModel):
    ollama_url: UrlValue | None = None


class PullRequest(BaseModel):
    model: ModelName
    ollama_url: UrlValue | None = None


class PullList(BaseModel):
    pulls: list[Pull]
