from mcp_servers.outfit_mcp.data.gateway.serpapi.authentication_gateway import AuthenticationGateway
from mcp_servers.outfit_mcp.data.model.outfit_errors import ProviderRejectedError, ProviderUnavailableError


class CredentialsService:
    @staticmethod
    async def validate_key(api_key: str) -> dict:
        api_key = api_key.strip()
        if not api_key:
            return {"success": False, "error": "empty_key"}
        try:
            valid = await AuthenticationGateway.is_key_valid(api_key)
        except ProviderUnavailableError as exc:
            return {"success": False, "error": "serpapi_unavailable", "detail": exc.reason}
        except ProviderRejectedError as exc:
            return {"success": False, "error": "serpapi_unavailable", "detail": exc.message or exc.kind}
        if not valid:
            return {"success": False, "error": "invalid_key"}
        return {"success": True, "data": api_key}
