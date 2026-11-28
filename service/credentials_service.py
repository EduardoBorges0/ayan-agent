from data.gateway import settings_gateway
from data.gateway.api_key_gateway import ApiKeyGateway, ProviderUnavailableError
from service.chat_service import ChatService


class CredentialsService:
    @staticmethod
    def openai_key_configured() -> bool:
        return bool(settings_gateway.get_api_key())

    @staticmethod
    def openai_key_comes_from_env() -> bool:
        return settings_gateway.api_key_comes_from_env()

    @staticmethod
    def get_model() -> str | None:
        return settings_gateway.get_model()

    @staticmethod
    async def openai_models(key: str | None = None) -> dict:
        candidate = key or settings_gateway.get_api_key()
        if not candidate:
            return {"success": False, "error": "setup_required"}
        return await ChatService.available_models(candidate)

    @staticmethod
    def save_openai_key(key: str) -> None:
        settings_gateway.save_api_key(key)

    @staticmethod
    def save_model(model: str) -> None:
        settings_gateway.save_model(model)

    @staticmethod
    def delete_openai_key() -> bool:
        return settings_gateway.delete_api_key()

    @staticmethod
    def optional_key_configured(provider: str) -> bool:
        readers = {
            "tmdb": settings_gateway.get_tmdb_api_key,
            "lastfm": settings_gateway.get_lastfm_api_key,
            "serpapi": settings_gateway.get_serpapi_api_key,
        }
        return bool(readers[provider]())

    @staticmethod
    def save_optional_key(provider: str, key: str) -> None:
        writers = {
            "tmdb": settings_gateway.save_tmdb_api_key,
            "lastfm": settings_gateway.save_lastfm_api_key,
            "serpapi": settings_gateway.save_serpapi_api_key,
        }
        writers[provider](key)

    @staticmethod
    async def validate_key(provider: str, key: str) -> dict:
        validators = {
            "tmdb": ApiKeyGateway.validate_tmdb,
            "lastfm": ApiKeyGateway.validate_lastfm,
            "serpapi": ApiKeyGateway.validate_serpapi,
        }
        key = key.strip()
        if not key:
            return {"success": False, "error": "empty_key"}
        try:
            valid = await validators[provider](key)
        except ProviderUnavailableError as exc:
            return {"success": False, "error": f"{provider}_unavailable", "detail": str(exc)}
        if not valid:
            return {"success": False, "error": "invalid_key"}
        return {"success": True, "data": key}
