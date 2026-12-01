from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel


@dataclass(frozen=True)
class StoredMessage:
    id: int
    role: Literal["user", "assistant"]
    content: str  # o que o modelo vê
    display: dict  # o que a app mostra


@dataclass(frozen=True)
class StoredConversation:
    id: int
    title: str
    summary: str | None
    messages: list[StoredMessage]


class ConversationInfo(BaseModel):
    id: int
    title: str
    created_at: str
    updated_at: str
    message_count: int


class ConversationList(BaseModel):
    conversations: list[ConversationInfo]
    total: int
