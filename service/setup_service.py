import asyncio
from urllib.parse import urlsplit

from load_env import LASTFM_API_KEY, OPENAI_MODEL, SERPAPI_API_KEY, TMDB_API_KEY
from service.credentials_service import CredentialsService


_OPTIONAL = {
    "tmdb": TMDB_API_KEY,
    "lastfm": LASTFM_API_KEY,
    "serpapi": SERPAPI_API_KEY,
}


def normalize_ollama_url(url: str) -> str | None:
    """Aceita só http(s)://host[:porta]. Tira a barra final e um /v1 colado por engano."""
    url = url.strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[: -len("/v1")]
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    return url


class SetupService:
    @staticmethod
    def status() -> dict:
        provider = CredentialsService.get_provider()
        model = CredentialsService.get_model()
        has_key = CredentialsService.openai_key_configured()
        return {
            "ready": bool(model and (provider == "ollama" or has_key)),
            "provider": provider,
            "model": model,
            "model_from_env": bool(OPENAI_MODEL) and provider == "openai",
            "ollama_url": CredentialsService.get_ollama_url(),
            "thinking": CredentialsService.get_thinking(),
            "openai": has_key,
            "openai_from_env": CredentialsService.openai_key_comes_from_env(),
            **{name: CredentialsService.optional_key_configured(name) for name in _OPTIONAL},
            **{f"{name}_from_env": bool(env) for name, env in _OPTIONAL.items()},
        }

    @staticmethod
    async def models(key: str, provider: str = "openai", ollama_url: str | None = None) -> dict:
        if provider == "ollama":
            url = normalize_ollama_url(ollama_url or CredentialsService.get_ollama_url())
            if url is None:
                return {"success": False, "error": "invalid_ollama_url"}
            return await CredentialsService.ollama_models(url)
        result = await CredentialsService.openai_models(key)
        if not result["success"]:
            return {"success": False, "error": result["error"]}
        return result

    @staticmethod
    async def save(values: dict[str, str | bool]) -> dict:
        provider = values.get("provider") or CredentialsService.get_provider()
        key = "" if CredentialsService.openai_key_comes_from_env() else values.get("openai", "")

        if provider == "ollama":
            url = normalize_ollama_url(values.get("ollama_url") or CredentialsService.get_ollama_url())
            if url is None:
                return {"success": False, "error": "invalid_ollama_url"}
            model = values.get("model") or CredentialsService.get_ollama_model()
            if not model:
                return {"success": False, "error": "model_required"}
            models = await CredentialsService.ollama_models(url)
            if not models["success"]:
                return models
            if model not in models["data"]:
                return {"success": False, "error": "invalid_model"}
            # Com o Ollama, a chave da OpenAI é opcional (só a usa a pesquisa de looks por foto).
            if key:
                checked = await SetupService.models(key)
                if not checked["success"]:
                    return checked
        else:
            model = OPENAI_MODEL or values.get("model") or CredentialsService.get_openai_model()
            if not model:
                return {"success": False, "error": "model_required"}
            models = await SetupService.models(key)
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
        if provider == "ollama":
            CredentialsService.save_ollama(model, url)
        else:
            if values.get("model") and not OPENAI_MODEL:
                CredentialsService.save_model(model)
            CredentialsService.use_openai()
        for (name, _), result in zip(changes, results):
            CredentialsService.save_optional_key(name, result["data"])
        if isinstance(values.get("thinking"), bool):
            CredentialsService.save_thinking(values["thinking"])
        return {"success": True, "data": SetupService.status()}
