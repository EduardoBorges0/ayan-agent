import asyncio
import hashlib
import json
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import chain
from pathlib import Path

from data.gateway.attachment_gateway import (
    AttachmentGateway,
    LocalDocumentUnavailableError,
    resolve_local_document,
)
from data.gateway.knowledge_gateway import KnowledgeGateway, KnowledgeGatewayError
from data.model.attachment_model import DOCUMENT_SUFFIXES, DocumentAttachment
from data.model.knowledge_model import KnowledgeChunk, TextSection
from service.document_text_service import DocumentTextError, extract_document_text, read_prepared_text

MAX_CHUNK_CHARS = 1200
_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(\S.*?)[ \t]*$", re.MULTILINE)
_PARAGRAPH = re.compile(r"\n[ \t]*\n+")


def _sections(part: TextSection) -> Iterator[TextSection]:
    start = 0
    section = part.section
    text = part.text.replace("\r\n", "\n").replace("\r", "\n")
    for heading in _HEADING.finditer(text):
        yield TextSection(text[start:heading.start()], part.page, section)
        start = heading.start()
        section = heading[1][:200]
    yield TextSection(text[start:], part.page, section)


def _split_text(text: str) -> Iterator[str]:
    chunk = ""
    for paragraph in _PARAGRAPH.split(text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        candidate = f"{chunk}\n\n{paragraph}" if chunk else paragraph
        if len(candidate) <= MAX_CHUNK_CHARS:
            chunk = candidate
            continue
        if chunk:
            yield chunk
        while len(paragraph) > MAX_CHUNK_CHARS:
            boundary = MAX_CHUNK_CHARS
            for space in range(boundary, boundary // 2, -1):
                if paragraph[space].isspace():
                    boundary = space
                    break
            yield paragraph[:boundary].rstrip()
            paragraph = paragraph[boundary:].lstrip()
        chunk = paragraph
    if chunk:
        yield chunk


def chunk_text(text: str | Iterable[TextSection], source: str) -> list[KnowledgeChunk]:
    """Divide texto preparado ou secções extraídas, preservando a respetiva origem."""
    parts = [TextSection(text)] if isinstance(text, str) else text
    sections = chain.from_iterable(_sections(part) for part in parts)
    chunks = (
        (piece, section.page, section.section)
        for section in sections
        for piece in _split_text(section.text)
    )
    result = []
    for position, (piece, page, section) in enumerate(chunks):
        encoded = json.dumps([source, position, page, section, piece], ensure_ascii=False).encode()
        identifier = hashlib.sha256(encoded).hexdigest()
        result.append(KnowledgeChunk(identifier, piece, source, page, section))
    return result


class KnowledgeService:
    @staticmethod
    def _document_chunks(attachment: DocumentAttachment, *, prepared: bool = False) -> list[KnowledgeChunk]:
        read = read_prepared_text if prepared else extract_document_text
        return chunk_text(read(attachment.path), attachment.name)

    @staticmethod
    async def index_document(attachment: DocumentAttachment, *, prepared: bool = False) -> int:
        chunks = await asyncio.to_thread(KnowledgeService._document_chunks, attachment, prepared=prepared)
        return await KnowledgeService.index_chunks(chunks)

    @staticmethod
    async def index_upload(name: str, data: str) -> dict:
        if not KnowledgeGateway.configured():
            return {"success": False, "error": "pinecone_setup_required"}
        if Path(name).suffix.lower() not in DOCUMENT_SUFFIXES:
            return {"success": False, "error": "invalid_attachment"}

        def prepare() -> list[KnowledgeChunk]:
            attachments = AttachmentGateway()
            try:
                identifier = attachments.save(name, data)
                return KnowledgeService._document_chunks(attachments.documents([identifier])[identifier])
            finally:
                attachments.close()

        return await KnowledgeService._index_prepared(prepare)

    @staticmethod
    async def index_path(path: Path) -> dict:
        if not KnowledgeGateway.configured():
            return {"success": False, "error": "pinecone_setup_required"}

        def prepare() -> list[KnowledgeChunk]:
            attachment = resolve_local_document(path)
            return KnowledgeService._document_chunks(attachment)

        return await KnowledgeService._index_prepared(prepare)

    @staticmethod
    async def _index_prepared(prepare: Callable[[], list[KnowledgeChunk]]) -> dict:
        try:
            chunks = await asyncio.to_thread(prepare)
        except LocalDocumentUnavailableError:
            return {"success": False, "error": "local_document_unavailable"}
        except DocumentTextError:
            return {"success": False, "error": "document_text_unavailable"}
        except ValueError:
            return {"success": False, "error": "invalid_attachment"}
        if not chunks:
            return {"success": False, "error": "document_text_unavailable"}
        try:
            count = await KnowledgeService.index_chunks(chunks)
        except KnowledgeGatewayError:
            return {"success": False, "error": "pinecone_unavailable"}
        return {"success": True, "data": {"chunks": count}}

    @staticmethod
    async def index_chunks(chunks: Sequence[KnowledgeChunk]) -> int:
        return await KnowledgeGateway.upsert(chunks) if chunks else 0

    @staticmethod
    async def save_note(text: str) -> int:
        text = text.strip()
        if not text or len(text) > MAX_CHUNK_CHARS:
            raise ValueError(f"A anotação deve ter entre 1 e {MAX_CHUNK_CHARS} caracteres.")
        identifier = hashlib.sha256(f"note:{text}".encode()).hexdigest()
        return await KnowledgeService.index_chunks([KnowledgeChunk(identifier, text, "Anotação pessoal")])

    @staticmethod
    async def search(query: str) -> list[dict]:
        return await KnowledgeGateway.search(query)
