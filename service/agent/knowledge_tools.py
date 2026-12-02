import json
from typing import Literal

from pydantic import BaseModel, Field

from data.gateway.knowledge_gateway import KnowledgeGatewayError
from data.model.agent_model import AgentTool, ToolContext, ToolDefinition, ToolOutcome
from service.document_text_service import DocumentTextError
from service.knowledge_service import MAX_CHUNK_CHARS, KnowledgeService


class _DocumentArgs(BaseModel):
    attachment_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    mode: Literal["extract", "prepared_text"]


class _NoteArgs(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHUNK_CHARS)


class _SearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_CHUNK_CHARS)


async def _index_document(arguments: str, context: ToolContext) -> ToolOutcome:
    args = _DocumentArgs.model_validate_json(arguments)
    attachment = context.documents.get(args.attachment_id)
    if attachment is None:
        return ToolOutcome("Indica o ID de um documento anexado nesta mensagem.", status="error")

    try:
        count = await KnowledgeService.index_document(attachment, prepared=args.mode == "prepared_text")
    except (DocumentTextError, KnowledgeGatewayError) as exc:
        return ToolOutcome(str(exc), status="error")
    if not count:
        return ToolOutcome("O documento está vazio. Nenhum trecho foi enviado.", status="error")
    return ToolOutcome(f"Indexei {count} trecho(s) de {attachment.name} no Pinecone.")


async def _save_note(arguments: str, context: ToolContext) -> ToolOutcome:
    text = _NoteArgs.model_validate_json(arguments).text.strip()
    if not text or text not in context.user_text:
        return ToolOutcome("Seleciona um trecho literal escrito pelo utilizador nesta mensagem.", status="error")
    try:
        await KnowledgeService.save_note(text)
    except (ValueError, KnowledgeGatewayError) as exc:
        return ToolOutcome(str(exc), status="error")
    return ToolOutcome("Anotação guardada no Pinecone como um único registo.")


async def _search(arguments: str, _context: ToolContext) -> ToolOutcome:
    query = _SearchArgs.model_validate_json(arguments).query.strip()
    if not query:
        return ToolOutcome("A consulta está vazia.", status="error")
    try:
        matches = await KnowledgeService.search(query)
    except KnowledgeGatewayError as exc:
        return ToolOutcome(str(exc), status="error")
    if not matches:
        return ToolOutcome("A base de conhecimento não devolveu resultados.")
    return ToolOutcome(json.dumps({"trechos": matches}, ensure_ascii=False))


INDEX_DOCUMENT_TOOL = AgentTool(
    ToolDefinition(
        name="index_knowledge_document",
        description="Indexa um documento anexado no Pinecone quando o utilizador pedir.",
        parameters={
            "type": "object",
            "properties": {
                "attachment_id": {"type": "string", "description": "ID do documento anexado nesta mensagem."},
                "mode": {
                    "type": "string",
                    "enum": ["extract", "prepared_text"],
                    "description": "extract: extrai texto antes de dividir. prepared_text: divide Markdown ou TXT direto.",
                },
            },
            "required": ["attachment_id", "mode"],
            "additionalProperties": False,
        },
    ),
    _index_document,
    requires_approval=False,
)

KNOWLEDGE_TOOLS = [
    AgentTool(
        ToolDefinition(
            name="save_knowledge_note",
            description="Guarda no Pinecone uma lista ou informação importante para consulta futura.",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Trecho literal da mensagem atual, sem reformular."},
                },
                "required": ["text"],
                "additionalProperties": False,
            },
        ),
        _save_note,
        requires_approval=False,
    ),
    AgentTool(
        ToolDefinition(
            name="search_knowledge",
            description="Procura nos documentos, livros e anotações guardados. Usa quando poderão conter a resposta.",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Consulta em texto."}},
                "required": ["query"],
                "additionalProperties": False,
            },
        ),
        _search,
        requires_approval=False,
    ),
]
