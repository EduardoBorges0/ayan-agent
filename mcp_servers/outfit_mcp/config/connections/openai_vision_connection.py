import httpx

from mcp_servers.outfit_mcp.config.connections.http_retry import send_with_retry
from mcp_servers.outfit_mcp.data.model.outfit_errors import ProviderRejectedError, ProviderUnavailableError
from mcp_servers.outfit_mcp.load_env import OPENAI_API_KEY, OPENAI_CHAT_URL, OPENAI_MODEL, OPENAI_TIMEOUT_SECONDS, USER_AGENT

PROVIDER = "openai"


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}"
    error = body.get("error") if isinstance(body, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return str(message or f"HTTP {response.status_code}")


class OpenAIVisionConnect:
    """Ligação física à OpenAI (Chat Completions) para o modelo de visão.

    Usa a chave e o modelo recebidos do agente por variáveis de ambiente. A chave vai num
    cabeçalho e nunca aparece nas mensagens de erro.
    """

    _client: httpx.AsyncClient | None = None

    @classmethod
    def _client_instance(cls) -> httpx.AsyncClient:
        if cls._client is None or cls._client.is_closed:
            cls._client = httpx.AsyncClient(timeout=OPENAI_TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT})
        return cls._client

    @classmethod
    async def close(cls) -> None:
        if cls._client is not None:
            await cls._client.aclose()
            cls._client = None

    @classmethod
    async def chat_completion(cls, payload: dict) -> dict:
        """Envia um pedido de chat com o modelo configurado. Devolve o JSON da resposta."""
        if not OPENAI_API_KEY or not OPENAI_MODEL:
            raise ProviderRejectedError(PROVIDER, "invalid_api_key", "A chave ou o modelo da OpenAI não foram recebidos do agente.")

        response = await send_with_retry(
            cls._client_instance(),
            PROVIDER,
            "POST",
            OPENAI_CHAT_URL,
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            json={**payload, "model": OPENAI_MODEL, "store": False},
        )
        if response.status_code == 401:
            raise ProviderRejectedError(PROVIDER, "invalid_api_key", _error_message(response))
        if response.status_code == 429:
            raise ProviderRejectedError(PROVIDER, "rate_limited", _error_message(response))
        if response.status_code >= 400:
            raise ProviderRejectedError(PROVIDER, "api_error", _error_message(response))
        try:
            body = response.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise ProviderUnavailableError(PROVIDER, "resposta inesperada da OpenAI")
        return body
