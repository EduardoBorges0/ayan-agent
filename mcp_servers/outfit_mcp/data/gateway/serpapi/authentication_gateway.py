from mcp_servers.outfit_mcp.config.connections.serpapi_connection import SerpApiConnect
from mcp_servers.outfit_mcp.data.model.outfit_errors import ProviderRejectedError
from mcp_servers.outfit_mcp.load_env import SERPAPI_ACCOUNT_URL


class AuthenticationGateway:
    @staticmethod
    async def is_key_valid(api_key: str) -> bool:
        """Valida a chave com o pedido de conta da SerpApi, que não gasta pesquisas.

        Levanta ProviderUnavailableError se a SerpApi não puder ser contactada.
        """
        try:
            await SerpApiConnect.request("GET", SERPAPI_ACCOUNT_URL, api_key=api_key)
        except ProviderRejectedError as exc:
            if exc.kind == "invalid_api_key":
                return False
            raise
        finally:
            await SerpApiConnect.close()
        return True
