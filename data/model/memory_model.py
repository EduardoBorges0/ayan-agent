from dataclasses import dataclass


@dataclass(frozen=True)
class Memory:
    id: int
    content: str
    created_at: str


@dataclass(frozen=True)
class MemoryList:
    summary: str | None
    memories: list[Memory]
