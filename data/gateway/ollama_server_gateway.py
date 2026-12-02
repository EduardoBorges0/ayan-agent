"""O processo servidor do Ollama nesta máquina: onde está instalado, se responde, e arrancá-lo."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import httpx

from config.connections.ollama_http_connection import new_ollama_client


def _install_candidates() -> list[Path]:
    """Sítios onde os instaladores oficiais põem o executável (o PATH pode não estar atualizado)."""
    if sys.platform == "win32":
        paths = []
        if local_app_data := os.getenv("LOCALAPPDATA"):
            paths.append(Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe")
        if program_files := os.getenv("ProgramFiles"):
            paths.append(Path(program_files) / "Ollama" / "ollama.exe")
        return paths
    if sys.platform == "darwin":
        return [Path("/Applications/Ollama.app/Contents/Resources/ollama"), Path("/usr/local/bin/ollama")]
    return [Path("/usr/local/bin/ollama"), Path("/usr/bin/ollama")]


def find_executable() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    for candidate in _install_candidates():
        if candidate.is_file():
            return str(candidate)
    return None


async def version(base_url: str) -> str | None:
    """Versão do servidor, ou None se não responder."""
    try:
        async with new_ollama_client(base_url) as client:
            response = await client.get("/api/version")
    except httpx.HTTPError:
        return None
    if not response.is_success:
        return None
    try:
        value = response.json().get("version")
    except (ValueError, AttributeError):
        return None
    return value if isinstance(value, str) else ""


def spawn_server(executable: str, host: str, log_path: Path) -> None:
    """Arranca `ollama serve` em segundo plano, sem janela, desligado do backend.

    Continua a correr se o backend parar, como quando o próprio Ollama arranca com o sistema:
    assim não se perdem os modelos carregados entre reinícios.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OLLAMA_HOST": host}
    if sys.platform in {"win32", "linux"}:
        env.setdefault("OLLAMA_VULKAN", "1")
        env.setdefault("OLLAMA_IGPU_ENABLE", "1")
    options: dict = {"start_new_session": True}
    if sys.platform == "win32":
        options = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    with open(log_path, "ab") as log:
        subprocess.Popen(  # noqa: S603 - executável encontrado por nós, argumentos fixos
            [executable, "serve"],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            close_fds=True,
            **options,
        )
