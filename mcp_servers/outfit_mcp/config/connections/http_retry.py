import asyncio

import httpx

from mcp_servers.outfit_mcp.data.model.outfit_errors import ProviderUnavailableError
from mcp_servers.outfit_mcp.load_env import HTTP_MAX_ATTEMPTS, HTTP_RETRY_BACKOFF_SECONDS


async def send_with_retry(client: httpx.AsyncClient, provider: str, method: str, url: str, **kwargs) -> httpx.Response:
    """Envia um pedido e repete-o só em falhas transitórias (rede, 5xx).

    Respostas 4xx (incluindo 401 e 429) são devolvidas tal como chegam: cada ligação decide
    o que significam. As mensagens de erro nunca incluem o URL, porque este pode levar a chave API.
    """
    reason = "sem resposta"
    for attempt in range(1, HTTP_MAX_ATTEMPTS + 1):
        try:
            response = await client.request(method, url, **kwargs)
        except httpx.TransportError as exc:
            reason = f"falha de rede ({type(exc).__name__})"
        else:
            if response.status_code < 500:
                return response
            reason = f"resposta HTTP {response.status_code}"
        if attempt < HTTP_MAX_ATTEMPTS:
            await asyncio.sleep(HTTP_RETRY_BACKOFF_SECONDS * attempt)
    raise ProviderUnavailableError(provider, reason)
