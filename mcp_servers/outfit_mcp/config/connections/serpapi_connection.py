import httpx

from mcp_servers.outfit_mcp.config.connections.http_retry import send_with_retry
from mcp_servers.outfit_mcp.data.model.outfit_errors import ProviderRejectedError, ProviderUnavailableError
from mcp_servers.outfit_mcp.load_env import SERPAPI_API_KEY, SERPAPI_TIMEOUT_SECONDS, USER_AGENT

PROVIDER = "serpapi"
NO_RESULTS = "no_results"


def _json_or_none(response: httpx.Response) -> object | None:
    try:
        return response.json()
    except ValueError:
        return None


def _error_kind(status: int, message: str) -> str:
    text = message.lower()
    if status in (401, 403) or "invalid api key" in text:
        return "invalid_api_key"
    if status == 429 or "out of searches" in text or "rate limit" in text:
        return "rate_limited"
    if "hasn't returned any results" in text or "no results" in text:
        return NO_RESULTS
    return "api_error"


class SerpApiConnect:
    """Ligação física à SerpApi: cliente HTTP partilhado, chave API, timeout e retry.

    Os gateways usam apenas `request`; nunca veem a chave API. A SerpApi recebe a chave no URL,
    por isso as mensagens de erro nunca incluem o URL nem a chave.
    """

    _client: httpx.AsyncClient | None = None

    @classmethod
    def _client_instance(cls) -> httpx.AsyncClient:
        if cls._client is None or cls._client.is_closed:
            cls._client = httpx.AsyncClient(timeout=SERPAPI_TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT})
        return cls._client

    @classmethod
    async def close(cls) -> None:
        if cls._client is not None:
            await cls._client.aclose()
            cls._client = None

    @classmethod
    async def request(
        cls,
        method: str,
        url: str,
        *,
        params: dict[str, str | int] | None = None,
        files: dict | None = None,
        api_key: str | None = None,
    ) -> dict | None:
        """Chama a SerpApi. Devolve o JSON da resposta, ou None se a pesquisa não tem resultados.

        Levanta ProviderRejectedError (chave inválida, limite, erro da API) ou
        ProviderUnavailableError (sem resposta utilizável).

        `api_key` só é passado ao validar uma chave ainda não guardada (PUT /api/v1/setup).
        """
        key = api_key or SERPAPI_API_KEY
        if not key:
            raise ProviderRejectedError(PROVIDER, "invalid_api_key", "A variável de ambiente SERPAPI_API_KEY não está definida.")

        query = {**(params or {}), "api_key": key}
        if files is None:
            request_args = {"params": query}
        else:
            request_args = {"data": {"api_key": key}, "files": files, "params": dict(params or {})}
        response = await send_with_retry(cls._client_instance(), PROVIDER, method, url, **request_args)

        payload = _json_or_none(response)
        if not isinstance(payload, dict):
            raise ProviderUnavailableError(PROVIDER, f"resposta inesperada da SerpApi (HTTP {response.status_code})")
        error = payload.get("error")
        if error or response.status_code >= 400:
            message = str(error or f"HTTP {response.status_code}").replace(key, "***")
            kind = _error_kind(response.status_code, message)
            if kind == NO_RESULTS:
                return None
            raise ProviderRejectedError(PROVIDER, kind, message)
        return payload
