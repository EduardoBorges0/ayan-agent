import asyncio
import stat
from pathlib import Path

from mcp_servers.outfit_mcp.data.model.outfit_errors import PhotoError
from mcp_servers.outfit_mcp.load_env import MAX_PHOTO_BYTES

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


class PhotoGateway:
    @staticmethod
    async def read(path_text: str) -> bytes:
        """Lê uma foto do disco. O caminho tem de ser absoluto: este servidor corre noutra pasta
        de trabalho que o agente, por isso um caminho relativo apontaria para o sítio errado.

        Levanta PhotoError se o ficheiro não existir, não for suportado ou for demasiado grande.
        """
        text = (path_text or "").strip().strip('"').strip("'")
        if not text:
            raise PhotoError("Indica o caminho da foto.")
        path = Path(text).expanduser()
        if not path.is_absolute():
            raise PhotoError("Indica o caminho completo (absoluto) da foto.")
        if path.suffix.lower() not in ALLOWED_SUFFIXES:
            raise PhotoError("Formato não suportado: usa uma foto JPG, PNG ou WebP.")

        try:
            info = await asyncio.to_thread(path.stat)
        except FileNotFoundError:
            raise PhotoError("A foto não existe nesse caminho.") from None
        except OSError as exc:
            raise PhotoError(f"Não consegui aceder à foto ({type(exc).__name__}).") from None
        if not stat.S_ISREG(info.st_mode):
            raise PhotoError("O caminho indicado não é um ficheiro.")
        if info.st_size > MAX_PHOTO_BYTES:
            raise PhotoError(f"A foto é demasiado grande (máximo {MAX_PHOTO_BYTES // (1024 * 1024)} MB).")

        try:
            return await asyncio.to_thread(path.read_bytes)
        except OSError as exc:
            raise PhotoError(f"Não consegui ler a foto ({type(exc).__name__}).") from None
