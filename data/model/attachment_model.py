from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field

MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024
MAX_ATTACHMENT_DATA_LENGTH = 4 * ((MAX_ATTACHMENT_BYTES + 2) // 3)
TEXT_DOCUMENT_SUFFIXES = frozenset({".md", ".txt"})
DOCUMENT_SUFFIXES = TEXT_DOCUMENT_SUFFIXES | {".pdf"}


@dataclass(frozen=True)
class DocumentAttachment:
    path: Path
    name: str


class DownloadRequest(BaseModel):
    file: Annotated[str, Field(min_length=1, max_length=240)]


class DownloadTicket(BaseModel):
    ticket: str
