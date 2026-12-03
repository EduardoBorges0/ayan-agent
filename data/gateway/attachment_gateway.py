import base64
import binascii
import io
import os
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory
from uuid import uuid4

from PIL import Image

from data.model.attachment_model import (
    DOCUMENT_SUFFIXES,
    MAX_ATTACHMENT_BYTES,
    MAX_ATTACHMENT_DATA_LENGTH,
    DocumentAttachment,
)
from load_env import USER_CONFIG_DIR

_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}


class LocalDocumentAccessError(ValueError):
    pass


class LocalDocumentUnavailableError(OSError):
    pass


def parse_local_document_path(value: str) -> Path:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    path = Path(value)
    # Normal UNC paths are supported. Device paths and alternate streams are not files.
    if (
        not path.is_absolute()
        or "\x00" in value
        or ".." in path.parts
        or path.anchor.startswith(("\\\\?\\", "\\\\.\\"))
    ):
        raise LocalDocumentAccessError()
    if os.name == "nt":
        is_reserved = getattr(os.path, "isreserved", None)
        reserved = is_reserved(value) if is_reserved else path.is_reserved()
        if reserved or any(":" in part for part in path.parts[1:]):
            raise LocalDocumentAccessError()
    if path.suffix.lower() not in DOCUMENT_SUFFIXES:
        raise ValueError("invalid_attachment")
    return path


def resolve_local_document(path: Path) -> DocumentAttachment:
    try:
        resolved = path.resolve(strict=True)
        is_file = S_ISREG(resolved.stat().st_mode)
    except (OSError, RuntimeError) as exc:
        raise LocalDocumentUnavailableError() from exc
    if not is_file or resolved.suffix.lower() not in DOCUMENT_SUFFIXES:
        raise ValueError("invalid_attachment")
    return DocumentAttachment(resolved, path.name)


class AttachmentGateway:
    def __init__(self):
        self._directory = None
        self._paths: dict[str, Path] = {}
        self._names: dict[str, str] = {}

    def save(self, name: str, encoded: str) -> str:
        suffix = Path(name).suffix.lower()
        if suffix not in _FORMATS and suffix not in DOCUMENT_SUFFIXES:
            raise ValueError("invalid_attachment")
        if len(encoded) > MAX_ATTACHMENT_DATA_LENGTH:
            raise ValueError("invalid_attachment")
        try:
            data = base64.b64decode(encoded, validate=True)
            if not data or len(data) > MAX_ATTACHMENT_BYTES:
                raise ValueError("invalid_attachment")
            if suffix in _FORMATS:
                with Image.open(io.BytesIO(data), formats=(_FORMATS[suffix],)) as image:
                    image.verify()
            elif suffix == ".pdf":
                if b"%PDF-" not in data[:1024]:
                    raise ValueError("invalid_attachment")
            elif "\x00" in data.decode("utf-8-sig"):
                raise ValueError("invalid_attachment")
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

    def documents(self, identifiers: list[str]) -> dict[str, DocumentAttachment]:
        return {
            identifier: DocumentAttachment(self._paths[identifier], self._names[identifier])
            for identifier in identifiers
            if self._paths[identifier].suffix in DOCUMENT_SUFFIXES
        }

    def close(self) -> None:
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None
        self._paths.clear()
        self._names.clear()
