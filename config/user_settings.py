import json

import keyring
from keyring.errors import PasswordDeleteError

from load_env import LASTFM_API_KEY, OPENAI_API_KEY, OPENAI_MODEL, SERPAPI_API_KEY, TMDB_API_KEY, USER_CONFIG_DIR

_KEYRING_SERVICE = "ayan"
_KEYRING_USERNAME = "openai_api_key"
_TMDB_KEYRING_USERNAME = "tmdb_api_key"
_LASTFM_KEYRING_USERNAME = "lastfm_api_key"
_SERPAPI_KEYRING_USERNAME = "serpapi_api_key"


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


def get_model() -> str | None:
    if OPENAI_MODEL:
        return OPENAI_MODEL
    path = _settings_path()
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("model")


def save_model(model: str) -> None:
    USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    _settings_path().write_text(json.dumps({"model": model}), encoding="utf-8")
