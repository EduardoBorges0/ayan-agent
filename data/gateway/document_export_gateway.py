import ctypes
import os
import re
from itertools import count
from pathlib import Path

_WINDOWS_RESERVED = re.compile(r"^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³])$", re.IGNORECASE)


def export_directory() -> Path:
    if os.name == "nt":
        buffer = ctypes.create_unicode_buffer(260)
        # CSIDL_PERSONAL identifica Documentos mesmo quando a pasta foi redirecionada.
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buffer) != 0:
            raise OSError("Não consegui localizar a pasta Documentos.")
        return Path(buffer.value) / "AyanDocumentos"
    return Path.home() / "Documents" / "AyanDocumentos"


def save_markdown(original_name: str, markdown: str) -> Path:
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(original_name).stem)[:100].strip(" .")
    stem = stem or "Documento"
    if _WINDOWS_RESERVED.fullmatch(stem.split(".", 1)[0].rstrip()):
        stem = f"_{stem}"
    root = export_directory().resolve()
    directory = root / stem
    directory.mkdir(parents=True, exist_ok=True)
    if directory.resolve() != directory:
        raise OSError("A pasta de extração aponta para outro local.")
    for number in count(1):
        name = f"{stem}.md" if number == 1 else f"{stem} ({number}).md"
        path = directory / name
        try:
            output = path.open("x", encoding="utf-8", newline="\n")
        except FileExistsError:
            continue
        try:
            with output:
                output.write(markdown)
        except OSError:
            path.unlink(missing_ok=True)
            raise
        return path


def find_markdown(identifier: str) -> Path:
    parts = identifier.split("/")
    if len(parts) != 2 or any(not part or part in {".", ".."} or "\\" in part or ":" in part for part in parts):
        raise FileNotFoundError
    root = export_directory().resolve()
    path = root.joinpath(*parts)
    if path.suffix != ".md" or path.resolve() != path or not path.is_file():
        raise FileNotFoundError
    return path
