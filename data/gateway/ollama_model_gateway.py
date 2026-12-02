"""Modelos instalados num servidor Ollama, pela API nativa (/api/...)."""
import json
from collections.abc import AsyncIterator

import httpx

from config.connections.ollama_http_connection import new_ollama_client, ollama_context_options


class OllamaUnavailableError(Exception):
    pass


def _json(response: httpx.Response) -> dict:
    if not response.is_success:
        raise OllamaUnavailableError(f"HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        raise OllamaUnavailableError("resposta inesperada")
    return payload


class OllamaModelGateway:
    @staticmethod
    async def list_installed(base_url: str) -> list[dict]:
        """Cada item: {name, size, parameter_size, quantization}."""
        try:
            async with new_ollama_client(base_url) as client:
                payload = _json(await client.get("/api/tags"))
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(type(exc).__name__) from None
        return [
            {
                "name": model["name"],
                "size": int(model.get("size") or 0),
                "parameter_size": (model.get("details") or {}).get("parameter_size") or None,
                "quantization": (model.get("details") or {}).get("quantization_level") or None,
            }
            for model in payload.get("models", [])
            if isinstance(model, dict) and isinstance(model.get("name"), str)
        ]

    @staticmethod
    async def capabilities(base_url: str, name: str) -> list[str] | None:
        """Capacidades declaradas pelo próprio modelo ("tools", "vision", ...). None se o Ollama não disser."""
        try:
            async with new_ollama_client(base_url) as client:
                payload = _json(await client.post("/api/show", json={"model": name}))
        except (httpx.HTTPError, OllamaUnavailableError):
            return None
        capabilities = payload.get("capabilities")
        return [str(item) for item in capabilities] if isinstance(capabilities, list) else None

    @staticmethod
    async def loaded_vram(base_url: str) -> int:
        """VRAM ocupada pelos modelos que o próprio Ollama tem carregados (o Ollama liberta-a se precisar)."""
        try:
            async with new_ollama_client(base_url) as client:
                payload = _json(await client.get("/api/ps"))
        except (httpx.HTTPError, OllamaUnavailableError):
            return 0
        return sum(int(model.get("size_vram") or 0) for model in payload.get("models", []) if isinstance(model, dict))

    @staticmethod
    async def preload(base_url: str, name: str, keep_alive: str) -> None:
        """Carrega o modelo na memória sem gerar nada (um pedido sem prompt só carrega)."""
        try:
            async with new_ollama_client(base_url, pulling=True) as client:
                _json(await client.post("/api/generate", json={
                    "model": name, "keep_alive": keep_alive, "options": ollama_context_options(),
                }))
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(type(exc).__name__) from None

    @staticmethod
    async def pull(base_url: str, name: str) -> AsyncIterator[dict]:
        """Descarrega o modelo. Produz o progresso do Ollama: {status, total?, completed?} ou {error}."""
        try:
            async with new_ollama_client(base_url, pulling=True) as client:
                async with client.stream("POST", "/api/pull", json={"model": name, "stream": True}) as response:
                    if not response.is_success:
                        raise OllamaUnavailableError(f"HTTP {response.status_code}")
                    async for line in response.aiter_lines():
                        if line.strip():
                            yield json.loads(line)
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(type(exc).__name__) from None
