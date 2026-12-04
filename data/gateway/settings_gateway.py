import json

import keyring
from keyring.errors import NoKeyringError, PasswordDeleteError

from load_env import (
    LASTFM_API_KEY,
    OLLAMA_BASE_URL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    PINECONE_API_KEY,
    PINECONE_INDEX_HOST,
    SERPAPI_API_KEY,
    TMDB_API_KEY,
    USER_CONFIG_DIR,
)

_KEYRING_SERVICE = "ayan"
_KEYRING_USERNAME = "openai_api_key"
_TMDB_KEYRING_USERNAME = "tmdb_api_key"
_LASTFM_KEYRING_USERNAME = "lastfm_api_key"
_SERPAPI_KEYRING_USERNAME = "serpapi_api_key"
_PINECONE_KEYRING_USERNAME = "pinecone_settings"
_AZURE_DOCUMENT_KEYRING_USERNAME = "azure_document_settings"


def get_azure_document_settings() -> tuple[str, str]:
    try:
        stored = keyring.get_password(_KEYRING_SERVICE, _AZURE_DOCUMENT_KEYRING_USERNAME)
    except NoKeyringError:
        return "", ""
    if not stored:
        return "", ""
    config = json.loads(stored)
    return config["endpoint"], config["api_key"]


def save_azure_document_settings(endpoint: str, api_key: str) -> None:
    if endpoint:
        keyring.set_password(_KEYRING_SERVICE, _AZURE_DOCUMENT_KEYRING_USERNAME, json.dumps({
            "endpoint": endpoint, "api_key": api_key,
        }))
    else:
        try:
            keyring.delete_password(_KEYRING_SERVICE, _AZURE_DOCUMENT_KEYRING_USERNAME)
        except PasswordDeleteError:
            pass


def pinecone_settings_from_env() -> tuple[bool, bool]:
    return bool(PINECONE_API_KEY), bool(PINECONE_INDEX_HOST)


def _stored_pinecone_settings() -> tuple[str, str, str]:
    try:
        stored = keyring.get_password(_KEYRING_SERVICE, _PINECONE_KEYRING_USERNAME)
    except NoKeyringError:
        stored = None
    if stored:
        key, index, host = json.loads(stored)
        return key, index, host
    return "", "", ""


def get_pinecone_settings() -> tuple[str, str, str]:
    """Returns the effective API key, index shown in settings, and index host."""
    if PINECONE_API_KEY and PINECONE_INDEX_HOST:
        return PINECONE_API_KEY, PINECONE_INDEX_HOST, PINECONE_INDEX_HOST
    key, index, host = _stored_pinecone_settings()
    return PINECONE_API_KEY or key, PINECONE_INDEX_HOST or index, PINECONE_INDEX_HOST or host


def save_pinecone_settings(key: str, index: str, host: str) -> None:
    saved_key, saved_index, saved_host = _stored_pinecone_settings()
    stored = (
        saved_key if PINECONE_API_KEY else key,
        saved_index if PINECONE_INDEX_HOST else index,
        saved_host if PINECONE_INDEX_HOST else host,
    )
    keyring.set_password(
        _KEYRING_SERVICE, _PINECONE_KEYRING_USERNAME, json.dumps(stored),
    )


def _settings_path():
    return USER_CONFIG_DIR / "settings.json"


def api_key_comes_from_env() -> bool:
    return bool(OPENAI_API_KEY)


def get_api_key() -> str | None:
    return OPENAI_API_KEY or keyring.get_password(_KEYRING_SERVICE, _KEYRING_USERNAME)


def save_api_key(api_key: str) -> None:
    keyring.set_password(_KEYRING_SERVICE, _KEYRING_USERNAME, api_key)


def delete_api_key() -> bool:
    try:
        keyring.delete_password(_KEYRING_SERVICE, _KEYRING_USERNAME)
    except PasswordDeleteError:
        return False
    return True


def get_tmdb_api_key() -> str | None:
    return TMDB_API_KEY or keyring.get_password(_KEYRING_SERVICE, _TMDB_KEYRING_USERNAME)


def save_tmdb_api_key(api_key: str) -> None:
    keyring.set_password(_KEYRING_SERVICE, _TMDB_KEYRING_USERNAME, api_key)


def get_lastfm_api_key() -> str | None:
    return LASTFM_API_KEY or keyring.get_password(_KEYRING_SERVICE, _LASTFM_KEYRING_USERNAME)


def save_lastfm_api_key(api_key: str) -> None:
    keyring.set_password(_KEYRING_SERVICE, _LASTFM_KEYRING_USERNAME, api_key)


def get_serpapi_api_key() -> str | None:
    return SERPAPI_API_KEY or keyring.get_password(_KEYRING_SERVICE, _SERPAPI_KEYRING_USERNAME)


def save_serpapi_api_key(api_key: str) -> None:
    keyring.set_password(_KEYRING_SERVICE, _SERPAPI_KEYRING_USERNAME, api_key)


def _read_settings() -> dict:
    path = _settings_path()
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _update_settings(**changes: str | bool) -> None:
    # Junta às definições existentes: guardar o modelo de um provedor não apaga o do outro.
    settings = {**_read_settings(), **changes}
    USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    _settings_path().write_text(json.dumps(settings), encoding="utf-8")


def get_provider() -> str:
    return "ollama" if _read_settings().get("provider") == "ollama" else "openai"


def save_provider(provider: str) -> None:
    _update_settings(provider=provider)


def get_openai_model() -> str | None:
    return OPENAI_MODEL or _read_settings().get("model")


def get_ollama_model() -> str | None:
    return _read_settings().get("ollama_model")


def get_ollama_url() -> str:
    return _read_settings().get("ollama_url") or OLLAMA_BASE_URL


def get_model() -> str | None:
    """Modelo do provedor ativo."""
    return get_ollama_model() if get_provider() == "ollama" else get_openai_model()


def save_model(model: str) -> None:
    """Guarda o modelo da OpenAI."""
    _update_settings(model=model)


def save_ollama(model: str, url: str) -> None:
    _update_settings(ollama_model=model, ollama_url=url)


def get_thinking() -> bool:
    # Ligado por omissão: o raciocínio aparece fechado na conversa e abre-se se o utilizador quiser.
    return _read_settings().get("thinking", True) is True


def save_thinking(enabled: bool) -> None:
    _update_settings(thinking=enabled)
