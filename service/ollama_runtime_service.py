import asyncio
import logging
import sys
from urllib.parse import urlsplit

from data.gateway import ollama_server_gateway
from data.gateway.ollama_model_gateway import OllamaModelGateway, OllamaUnavailableError
from load_env import OLLAMA_KEEP_ALIVE, USER_CONFIG_DIR

logger = logging.getLogger(__name__)

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
# O primeiro arranque do Ollama pode demorar (inicializa a GPU). Depois disto desiste-se.
START_TIMEOUT_SECONDS = 25.0
_POLL_SECONDS = 0.5


def is_local(base_url: str) -> bool:
    return urlsplit(base_url).hostname in _LOCAL_HOSTS


def _platform() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def _serve_host(base_url: str) -> str:
    """Valor de OLLAMA_HOST para o servidor escutar no endereço configurado (só local)."""
    port = urlsplit(base_url).port or 11434
    return f"127.0.0.1:{port}"


class OllamaRuntimeService:
    """Garante que o Ollama desta máquina está a correr, sem o utilizador abrir um terminal."""

    _lock = asyncio.Lock()
    _started_by_ayan = False

    @classmethod
    async def status(cls, base_url: str) -> dict:
        version = await ollama_server_gateway.version(base_url)
        local = is_local(base_url)
        return {
            "running": version is not None,
            "version": version or None,
            "installed": version is not None or (local and ollama_server_gateway.find_executable() is not None),
            "local": local,
            "started_by_ayan": cls._started_by_ayan and version is not None,
            "platform": _platform(),
        }

    @classmethod
    async def ensure_running(cls, base_url: str) -> dict:
        if await ollama_server_gateway.version(base_url) is not None:
            return {"success": True, "data": await cls.status(base_url)}
        if not is_local(base_url):
            return {"success": False, "error": "ollama_unavailable"}  # noutra máquina: não o podemos arrancar
        executable = ollama_server_gateway.find_executable()
        if executable is None:
            return {"success": False, "error": "ollama_not_installed"}

        async with cls._lock:  # dois pedidos ao mesmo tempo não arrancam dois servidores
            if await ollama_server_gateway.version(base_url) is None:
                logger.info("A arrancar o Ollama (%s).", executable)
                try:
                    ollama_server_gateway.spawn_server(
                        executable, _serve_host(base_url), USER_CONFIG_DIR / "ollama.log"
                    )
                except OSError as exc:
                    logger.warning("Não foi possível arrancar o Ollama: %s", exc)
                    return {"success": False, "error": "ollama_start_failed"}
                if not await cls._wait_until_up(base_url):
                    logger.warning("O Ollama não respondeu em %ss.", START_TIMEOUT_SECONDS)
                    return {"success": False, "error": "ollama_start_failed"}
                cls._started_by_ayan = True
        return {"success": True, "data": await cls.status(base_url)}

    @classmethod
    async def warm_up(cls, base_url: str, model: str | None) -> None:
        """Arranca o Ollama e carrega já o modelo, para a primeira mensagem não esperar por ele.

        Corre em segundo plano: falhar aqui não é um erro para o utilizador (o turno volta a tentar).
        """
        if not model or not (await cls.ensure_running(base_url))["success"]:
            return
        try:
            await OllamaModelGateway.preload(base_url, model, OLLAMA_KEEP_ALIVE)
            logger.info("Modelo %s carregado no Ollama.", model)
        except OllamaUnavailableError as exc:
            logger.warning("Não foi possível pré-carregar %s: %s", model, exc)

    @staticmethod
    async def _wait_until_up(base_url: str) -> bool:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + START_TIMEOUT_SECONDS
        while loop.time() < deadline:
            if await ollama_server_gateway.version(base_url) is not None:
                return True
            await asyncio.sleep(_POLL_SECONDS)
        return False
