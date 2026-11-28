from openai import AsyncOpenAI

from load_env import OPENAI_API_KEY, OPENAI_MAX_RETRIES, OPENAI_MODEL, OPENAI_TIMEOUT_SECONDS


class OpenAIConnect:
    _client: AsyncOpenAI | None = None
    _api_key: str | None = OPENAI_API_KEY
    _model: str | None = OPENAI_MODEL

    @classmethod
    def configure(cls, api_key: str | None, model: str | None = None) -> None:
        cls._api_key = api_key
        cls._model = model
        cls._client = None

    @classmethod
    def get_client(cls) -> AsyncOpenAI:
        if cls._client is None:
            if not cls._api_key:
                raise RuntimeError("A chave da OpenAI tem de estar configurada.")
            cls._client = cls.create_client(cls._api_key)
        return cls._client

    @staticmethod
    def create_client(api_key: str) -> AsyncOpenAI:
        return AsyncOpenAI(api_key=api_key, timeout=OPENAI_TIMEOUT_SECONDS, max_retries=OPENAI_MAX_RETRIES)

    @classmethod
    async def close(cls) -> None:
        if cls._client is not None:
            client, cls._client = cls._client, None
            await client.close()

    @classmethod
    def get_model(cls) -> str:
        if not cls._model:
            raise RuntimeError("O modelo da OpenAI tem de estar configurado.")
        return cls._model
