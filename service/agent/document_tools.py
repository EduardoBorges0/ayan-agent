import asyncio
import re
from typing import Literal

from pydantic import BaseModel, Field

from data.gateway.azure_document_gateway import AzureDocumentError
from data.gateway.settings_gateway import get_azure_document_settings
from data.model.agent_model import AgentTool, ToolContext, ToolDefinition, ToolOutcome
from service.document_export_service import export_pdf, pdf_pages
from service.document_text_service import DocumentTextError

_AZURE_REQUEST = re.compile(
    r"^\s*/?azure(?:\s+ocr)?[.!]?\s*$|"
    r"\b(?:use|usar|usa|utilize|utilizar|quero|prefiro|escolho)\b[^.!?\n]{0,80}\bazure\b|"
    r"\b(?:extra\w*|faça|faz|rode|execute|process\w*)\b[^.!?\n]{0,100}\b(?:com|via|pela|pelo|no|na)\s+(?:o\s+|a\s+)?azure\b",
    re.IGNORECASE,
)
_NEGATIVE = re.compile(r"\b(?:não|nao|sem|evite|dispenso|nunca)\b", re.IGNORECASE)


class _ExtractArgs(BaseModel):
    attachment_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    method: Literal["local", "azure"]
    first_page: int | None = Field(default=None, ge=1)
    last_page: int | None = Field(default=None, ge=1)


def explicit_azure_request(text: str) -> bool:
    return any(
        _AZURE_REQUEST.search(sentence) and not _NEGATIVE.search(sentence)
        for sentence in re.split(r"[.!?\n]+", text)
    )


async def _extract_pdf(arguments: str, context: ToolContext) -> ToolOutcome:
    args = _ExtractArgs.model_validate_json(arguments)
    attachment = (context.documents or context.recent_pdf_documents).get(args.attachment_id)
    if attachment is None or attachment.path.suffix.lower() != ".pdf":
        return ToolOutcome("Seleciona um PDF anexado nesta conversa.", status="error")

    azure = None
    try:
        pages = await asyncio.to_thread(pdf_pages, attachment.path, args.first_page, args.last_page)
        if args.method == "azure":
            if not explicit_azure_request(context.user_text):
                return ToolOutcome(
                    "O utilizador precisa pedir Azure explicitamente. Sugere que responda «Use Azure».",
                    status="refused",
                )
            azure = get_azure_document_settings()
            if not all(azure):
                return ToolOutcome("Configura o Azure Document Intelligence em Configuração → Integrações.", status="error")
            if not await context.request_approval(
                "Enviar PDF ao Azure Document Intelligence para OCR?\n"
                f"Arquivo: {attachment.name}\nPáginas a analisar: {pages.label} ({pages.count}).\n"
                "O PDF será enviado à Microsoft. A Azure pode cobrar pelas páginas analisadas conforme o plano."
            ):
                return ToolOutcome("Envio do PDF à Azure recusado ou expirado.", status="refused")
        path, returned = await export_pdf(attachment, pages, azure)
    except (AzureDocumentError, DocumentTextError) as exc:
        return ToolOutcome(str(exc), status="error")
    except OSError:
        return ToolOutcome("Não consegui salvar o Markdown na pasta Documentos/AyanDocumentos.", status="error")

    message = f"Markdown salvo em {path}"
    if returned < pages.count:
        message += f"\nExtração parcial: {returned} de {pages.count} página(s) solicitada(s) retornadas."
    return ToolOutcome(
        message,
        display=message,
        display_data={
            "kind": "document_export",
            "file": f"{path.parent.name}/{path.name}",
            "filename": path.name,
        },
    )


EXTRACT_PDF_TOOL = AgentTool(
    ToolDefinition(
        name="extract_pdf_markdown",
        description="Extrai texto de um PDF anexado e salva um Markdown. Usa Azure somente após um pedido explícito.",
        parameters={
            "type": "object",
            "properties": {
                "attachment_id": {"type": "string", "description": "ID do PDF anexado na conversa."},
                "method": {"type": "string", "enum": ["local", "azure"]},
                "first_page": {"type": "integer", "minimum": 1},
                "last_page": {"type": "integer", "minimum": 1},
            },
            "required": ["attachment_id", "method"],
            "additionalProperties": False,
        },
    ),
    _extract_pdf,
)
