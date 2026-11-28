import httpx

from config.connections.provider_validation_connection import new_validation_client


class ProviderUnavailableError(Exception):
    pass


async def _get(url: str, *, params: dict | None = None, headers: dict | None = None) -> httpx.Response:
    try:
        async with new_validation_client() as client:
            return await client.get(url, params=params, headers=headers)
    except httpx.HTTPError as exc:
        raise ProviderUnavailableError(f"falha de rede ({type(exc).__name__})") from None


def _payload(response: httpx.Response) -> dict:
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        raise ProviderUnavailableError(f"resposta inesperada (HTTP {response.status_code})")
    return payload


class ApiKeyGateway:
    @staticmethod
    async def validate_tmdb(key: str) -> bool:
        headers = {"Accept": "application/json"}
        params = None
        if key.startswith("eyJ") and key.count(".") == 2:
            headers["Authorization"] = f"Bearer {key}"
        else:
            params = {"api_key": key}
        response = await _get("https://api.themoviedb.org/3/authentication", params=params, headers=headers)
        if response.status_code == 401:
            return False
        if not response.is_success:
            raise ProviderUnavailableError(f"HTTP {response.status_code}")
        return True

    @staticmethod
    async def validate_lastfm(key: str) -> bool:
        response = await _get("https://ws.audioscrobbler.com/2.0/", params={
            "method": "artist.search", "artist": "a", "limit": 1, "api_key": key, "format": "json",
        })
        error = _payload(response).get("error")
        if str(error) in {"10", "26"}:
            return False
        if error or not response.is_success:
            raise ProviderUnavailableError(f"resposta inesperada (HTTP {response.status_code})")
        return True

    @staticmethod
    async def validate_serpapi(key: str) -> bool:
        response = await _get("https://serpapi.com/account.json", params={"api_key": key})
        if response.status_code in (401, 403):
            return False
        error = _payload(response).get("error")
        if "invalid api key" in str(error).lower():
            return False
        if error or not response.is_success:
            raise ProviderUnavailableError(f"resposta inesperada (HTTP {response.status_code})")
        return True
