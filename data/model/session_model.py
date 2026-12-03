from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from data.model.attachment_model import MAX_ATTACHMENT_DATA_LENGTH
from data.model.error_model import coded

MAX_MESSAGE_LENGTH = 8000
MAX_ATTACHMENTS_PER_MESSAGE = 5

AttachmentId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]


class ToolState(BaseModel):
    name: str
    approved: bool
    requires_approval: bool


class SessionState(BaseModel):
    workspace: str
    servers: dict[str, int]
    warnings: list[str]
    tools: list[ToolState]


class StartSessionRequest(BaseModel):
    workspace: Annotated[str | None, Field(pattern=r"\S"), coded("invalid_workspace")] = None


class SendMessageRequest(BaseModel):
    text: Annotated[str, Field(max_length=MAX_MESSAGE_LENGTH), coded("invalid_message")]
    attachment_ids: Annotated[
        list[AttachmentId], Field(max_length=MAX_ATTACHMENTS_PER_MESSAGE), coded("invalid_attachment")
    ] = []


class MessageAccepted(BaseModel):
    accepted: Literal[True] = True


class ApprovalAnswer(BaseModel):
    approved: StrictBool


class AttachmentUpload(BaseModel):
    name: Annotated[str, Field(max_length=255), coded("invalid_attachment")]
    data: Annotated[str, Field(max_length=MAX_ATTACHMENT_DATA_LENGTH), coded("invalid_attachment")]


class AttachmentCreated(BaseModel):
    id: str


class AttachmentIndexed(BaseModel):
    chunks: int


class AttachmentPath(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Annotated[str, Field(min_length=1, max_length=32767)]


class IndexPathApproval(BaseModel):
    id: str
    path: str


class Event(BaseModel):
    model_config = ConfigDict(extra="allow")

    seq: int
    version: int
    event: str


class EventPage(BaseModel):
    events: list[Event]
    next_cursor: int
