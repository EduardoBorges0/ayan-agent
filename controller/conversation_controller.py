from typing import Annotated

from fastapi import APIRouter, Path, Query, Response, status

from controller.dependencies import Session
from controller.errors import data_or_raise
from data.model.conversation_model import ConversationList
from service.conversation_service import ConversationService

router = APIRouter()

ConversationId = Annotated[int, Path(gt=0, lt=2**63)]


@router.get("", response_model=ConversationList)
async def list_conversations(
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    return data_or_raise(await ConversationService.list_page(limit, offset))


@router.post("/{conversation_id}/open", status_code=status.HTTP_204_NO_CONTENT)
async def open_conversation(session: Session, conversation_id: ConversationId) -> Response:
    data_or_raise(await session.open_conversation(conversation_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(session: Session, conversation_id: ConversationId) -> Response:
    data_or_raise(await session.delete_conversation(conversation_id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)
