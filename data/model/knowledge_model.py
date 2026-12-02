from dataclasses import dataclass


@dataclass(frozen=True)
class TextSection:
    text: str
    page: int | None = None
    section: str | None = None


@dataclass(frozen=True)
class KnowledgeChunk:
    id: str
    text: str
    source: str
    page: int | None = None
    section: str | None = None
