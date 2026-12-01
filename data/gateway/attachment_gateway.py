import base64
import binascii
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from PIL import Image

from data.model.attachment_model import MAX_ATTACHMENT_DATA_LENGTH, MAX_PHOTO_BYTES
from load_env import USER_CONFIG_DIR

_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}


class AttachmentGateway:
    def __init__(self):
        self._directory = None
        self._paths: dict[str, Path] = {}
        self._names: dict[str, str] = {}

    def save(self, name: str, encoded: str) -> str:
        suffix = Path(name).suffix.lower()
        if suffix not in _FORMATS or len(encoded) > MAX_ATTACHMENT_DATA_LENGTH:
            raise ValueError("invalid_attachment")
        try:
            data = base64.b64decode(encoded, validate=True)
            if len(data) > MAX_PHOTO_BYTES:
                raise ValueError("invalid_attachment")
            with Image.open(io.BytesIO(data), formats=(_FORMATS[suffix],)) as image:
                image.verify()
        except (binascii.Error, OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError("invalid_attachment") from exc

        if self._directory is None:
            USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            self._directory = TemporaryDirectory(prefix="attachments-", dir=USER_CONFIG_DIR)
        identifier = uuid4().hex
        path = Path(self._directory.name).resolve() / f"{identifier}{suffix}"
        path.write_bytes(data)
        self._paths[identifier] = path
        self._names[identifier] = Path(name).name
        return identifier

    def paths(self, identifiers: list[str]) -> tuple[Path, ...]:
        return tuple(self._paths[identifier] for identifier in identifiers)

    def names(self, identifiers: list[str]) -> list[str]:
        return [self._names[identifier] for identifier in identifiers]

    def close(self) -> None:
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None
        self._paths.clear()
        self._names.clear()
