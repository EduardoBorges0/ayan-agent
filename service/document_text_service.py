from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from data.model.attachment_model import TEXT_DOCUMENT_SUFFIXES
from data.model.knowledge_model import TextSection


class DocumentTextError(ValueError):
    pass


def read_prepared_text(path: Path) -> str:
    if path.suffix.lower() not in TEXT_DOCUMENT_SUFFIXES:
        raise DocumentTextError("O chunking direto aceita ficheiros Markdown e TXT.")
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise DocumentTextError("Não consegui ler o ficheiro como texto UTF-8.") from exc


def extract_document_text(path: Path, *, first_page: int = 1, last_page: int | None = None) -> list[TextSection]:
    if path.suffix.lower() != ".pdf":
        return [TextSection(read_prepared_text(path))]
    try:
        with path.open("rb") as file:
            reader = PdfReader(file)
            if reader.is_encrypted:
                raise DocumentTextError("O PDF está protegido por palavra-passe.")
            pages = [
                TextSection(reader.pages[number - 1].extract_text(), page=number)
                for number in range(first_page, (last_page or len(reader.pages)) + 1)
            ]
    except DocumentTextError:
        raise
    except (OSError, PyPdfError, ValueError, IndexError, RecursionError) as exc:
        raise DocumentTextError("Não consegui extrair o texto do PDF.") from exc

    if not any(page.text.strip() for page in pages):
        raise DocumentTextError("O PDF não tem texto extraível. Para um PDF digitalizado, usa texto obtido por OCR.")
    return pages
