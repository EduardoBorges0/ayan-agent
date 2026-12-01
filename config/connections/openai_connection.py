from openai import AsyncOpenAI

from load_env import (
    OLLAMA_TIMEOUT_SECONDS,
    OPENAI_API_KEY,
    OPENAI_MAX_RETRIES,
    OPENAI_MODEL,
    OPENAI_TIMEOUT_SECONDS,
)

# O Ollama não pede chave, mas o SDK exige uma string não vazia.
_OLLAMA_PLACEHOLDER_KEY = "ollama"


def ollama_api_url(base_url: str) -> str:
    """Endereço da API compatível com a OpenAI que o Ollama expõe em /v1."""
    return base_url.rstrip("/") + "/v1"


class OpenAIConnect:
    """Cliente do protocolo da OpenAI. Serve a OpenAI e o Ollama (que expõe a mesma API em /v1)."""

    _client: AsyncOpenAI | None = None
    _api_key: str | None = OPENAI_API_KEY
    _model: str | None = OPENAI_MODEL
    _ollama_url: str | None = None
    _thinking: bool = False

    @classmethod
    def configure(
        cls, api_key: str | None, model: str | None = None, ollama_url: str | None = None, thinking: bool = False
    ) -> None:
        cls._api_key = api_key
        cls._model = model
        cls._ollama_url = ollama_url
        cls._thinking = thinking
        cls._client = None

    @classmethod
    def is_local(cls) -> bool:
        return cls._ollama_url is not None

    @classmethod
    def thinking(cls) -> bool:
        """Deixar o modelo local raciocinar (mais lento, mas o raciocínio pode ser mostrado)."""
        return cls._thinking

    @classmethod
    def get_client(cls) -> AsyncOpenAI:
        if cls._client is None:
            if cls._ollama_url is not None:
                cls._client = cls.create_ollama_client(cls._ollama_url)
            elif not cls._api_key:
                raise RuntimeError("A chave da OpenAI tem de estar configurada.")
            else:
                cls._client = cls.create_client(cls._api_key)
        return cls._client

    @staticmethod
    def create_client(api_key: str) -> AsyncOpenAI:
        return AsyncOpenAI(api_key=api_key, timeout=OPENAI_TIMEOUT_SECONDS, max_retries=OPENAI_MAX_RETRIES)

    @staticmethod
    def create_ollama_client(base_url: str) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=_OLLAMA_PLACEHOLDER_KEY,
            base_url=ollama_api_url(base_url),
            timeout=OLLAMA_TIMEOUT_SECONDS,
            max_retries=OPENAI_MAX_RETRIES,
        )

    @classmethod
    async def close(cls) -> None:
        if cls._client is not None:
            client, cls._client = cls._client, None
            await client.close()

    @classmethod
    def get_model(cls) -> str:
        if not cls._model:
            raise RuntimeError("O modelo tem de estar configurado.")
        return cls._model
