from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StrictBool, StringConstraints

MAX_KEY_LENGTH = 2048
MAX_URL_LENGTH = 512

SetupValue = Annotated[str, StringConstraints(strip_whitespace=True, max_length=MAX_KEY_LENGTH)]
UrlValue = Annotated[str, StringConstraints(strip_whitespace=True, max_length=MAX_URL_LENGTH)]
Provider = Literal["openai", "ollama"]


class SetupStatus(BaseModel):
    ready: bool
    provider: Provider
    model: str | None
    model_from_env: bool
    ollama_url: str
    thinking: bool  # mostrar o raciocínio (só modelos locais o expõem)
    openai: bool
    openai_from_env: bool
    tmdb: bool
    lastfm: bool
    serpapi: bool
    tmdb_from_env: bool
    lastfm_from_env: bool
    serpapi_from_env: bool


class ModelsRequest(BaseModel):
    key: SetupValue = ""
    provider: Provider = "openai"
    ollama_url: UrlValue | None = None


class ModelList(BaseModel):
    models: list[str]


class SetupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Provider | None = None
    ollama_url: UrlValue | None = None
    thinking: StrictBool | None = None
    openai: SetupValue | None = None
    model: SetupValue | None = None
    tmdb: SetupValue | None = None
    lastfm: SetupValue | None = None
    serpapi: SetupValue | None = None


class PineconeStatus(BaseModel):
    configured: bool
    key_configured: bool
    key_from_env: bool
    index: str
    index_from_env: bool


class PineconeSetupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: Annotated[str, StringConstraints(strip_whitespace=True, max_length=1024)] = ""
    index: UrlValue


class AzureDocumentStatus(BaseModel):
    configured: bool
    endpoint: str


class AzureDocumentSetupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    endpoint: UrlValue
    api_key: SetupValue = ""
