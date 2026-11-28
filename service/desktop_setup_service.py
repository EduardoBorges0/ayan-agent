import asyncio

from load_env import LASTFM_API_KEY, OPENAI_MODEL, SERPAPI_API_KEY, TMDB_API_KEY
from service.credentials_service import CredentialsService


_OPTIONAL = {
    "tmdb": TMDB_API_KEY,
    "lastfm": LASTFM_API_KEY,
    "serpapi": SERPAPI_API_KEY,
}


class DesktopSetupService:
    @staticmethod
    def status() -> dict:
        model = CredentialsService.get_model()
        has_key = CredentialsService.openai_key_configured()
        return {
            "ready": bool(model and has_key),
            "model": model,
            "model_from_env": bool(OPENAI_MODEL),
            "openai": has_key,
            "openai_from_env": CredentialsService.openai_key_comes_from_env(),
            **{name: CredentialsService.optional_key_configured(name) for name in _OPTIONAL},
            **{f"{name}_from_env": bool(env) for name, env in _OPTIONAL.items()},
        }

    @staticmethod
    async def models(key: str) -> dict:
        result = await CredentialsService.openai_models(key)
        if not result["success"]:
            return {"success": False, "error": result["error"]}
        return result

    @staticmethod
    async def save(values: dict[str, str]) -> dict:
        key = "" if CredentialsService.openai_key_comes_from_env() else values.get("openai", "")
        model = OPENAI_MODEL or values.get("model") or CredentialsService.get_model()
        if not model:
            return {"success": False, "error": "model_required"}
        models = await DesktopSetupService.models(key)
        if not models["success"]:
            return models
        if model not in models["data"]:
            return {"success": False, "error": "invalid_model"}

        changes = [(name, values[name]) for name, env in _OPTIONAL.items() if values.get(name) and not env]
        results = await asyncio.gather(*(CredentialsService.validate_key(name, value) for name, value in changes))
        for (name, _), result in zip(changes, results):
            if not result["success"]:
                return {"success": False, "error": result["error"], "provider": name}

        if key:
            CredentialsService.save_openai_key(key)
        if values.get("model") and not OPENAI_MODEL:
            CredentialsService.save_model(model)
        for (name, _), result in zip(changes, results):
            CredentialsService.save_optional_key(name, result["data"])
        return {"success": True, "data": DesktopSetupService.status()}
