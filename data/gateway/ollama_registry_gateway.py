"""Tamanhos de download dos modelos, lidos do manifesto no registo oficial do Ollama."""
import httpx

from config.connections.ollama_http_connection import new_registry_client

_MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"


class RegistryUnavailableError(Exception):
    pass


class OllamaRegistryGateway:
    @staticmethod
    async def download_size(name: str) -> int | None:
        """Soma das camadas do manifesto. None se o modelo não existir no registo."""
        family, _, tag = name.partition(":")
        try:
            async with new_registry_client() as client:
                response = await client.get(
                    f"/v2/library/{family}/manifests/{tag or 'latest'}", headers={"Accept": _MANIFEST}
                )
        except httpx.HTTPError as exc:
            raise RegistryUnavailableError(type(exc).__name__) from None
        if response.status_code == 404:
            return None
        if not response.is_success:
            raise RegistryUnavailableError(f"HTTP {response.status_code}")
        try:
            layers = response.json()["layers"]
            return sum(int(layer["size"]) for layer in layers)
        except (ValueError, KeyError, TypeError):
            raise RegistryUnavailableError("manifesto inesperado") from None
