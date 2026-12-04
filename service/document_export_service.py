import asyncio
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from data.gateway import azure_document_gateway, document_export_gateway
from data.model.attachment_model import DocumentAttachment
from service.document_text_service import DocumentTextError, extract_document_text


@dataclass(frozen=True)
class PdfPages:
    first: int
    last: int

    @property
    def label(self) -> str:
        return str(self.first) if self.first == self.last else f"{self.first}-{self.last}"

    @property
    def count(self) -> int:
        return self.last - self.first + 1


def pdf_pages(path: Path, first: int | None, last: int | None) -> PdfPages:
    try:
        with path.open("rb") as stream:
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise DocumentTextError("O PDF está protegido por palavra-passe.")
            total = len(reader.pages)
    except DocumentTextError:
        raise
    except (OSError, PyPdfError, ValueError, RecursionError) as exc:
        raise DocumentTextError("Não consegui determinar as páginas do PDF.") from exc
    start = first or 1
    end = last or total
    if not 1 <= start <= end <= total:
        raise DocumentTextError(f"Indica um intervalo válido. O PDF tem {total} página(s).")
    return PdfPages(start, end)


async def export_pdf(
    attachment: DocumentAttachment,
    pages: PdfPages,
    azure: tuple[str, str] | None = None,
) -> tuple[Path, int]:
    if azure:
        endpoint, key = azure
        sections = await azure_document_gateway.read_pdf(endpoint, key, attachment.path, pages.label)
        method = "Azure Document Intelligence (OCR)"
    else:
        sections = await asyncio.to_thread(
            extract_document_text, attachment.path, first_page=pages.first, last_page=pages.last
        )
        method = "Extração local"
    sections = [section for section in sections if section.page is not None and pages.first <= section.page <= pages.last]
    if not any(section.text.strip() for section in sections):
        raise DocumentTextError("As páginas solicitadas não têm texto extraível pelo método escolhido.")
    markdown = [
        f"# {attachment.name}",
        f"Método: {method}\n\nPáginas solicitadas: {pages.label}. Páginas retornadas: {len(sections)}.",
        *(f"## Página {section.page}\n\n{section.text.strip()}" for section in sections),
    ]
    path = await asyncio.to_thread(document_export_gateway.save_markdown, attachment.name, "\n\n".join(markdown) + "\n")
    return path, len(sections)
