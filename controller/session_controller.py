from fastapi import APIRouter, Response, status

from controller.dependencies import Session
from controller.errors import data_or_raise
from data.model.session_model import (
    ApprovalAnswer,
    MessageAccepted,
    SendMessageRequest,
    SessionState,
    StartSessionRequest,
)

router = APIRouter()


@router.get("", response_model=SessionState)
async def get_session(session: Session):
    return data_or_raise(await session.state())


@router.post("", response_model=SessionState)
async def start_session(session: Session, body: StartSessionRequest | None = None):
    return data_or_raise(await session.start_session(body.workspace if body else None))


@router.post("/conversation", status_code=status.HTTP_204_NO_CONTENT)
async def new_conversation(session: Session) -> Response:
    data_or_raise(await session.new_conversation())
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/messages", status_code=status.HTTP_202_ACCEPTED, response_model=MessageAccepted)
async def send_message(session: Session, body: SendMessageRequest):
    data_or_raise(await session.send_message(body.text, body.attachment_ids))
    return MessageAccepted()


@router.post("/turn/cancel", status_code=status.HTTP_204_NO_CONTENT)
async def cancel_turn(session: Session) -> Response:
    data_or_raise(await session.cancel_turn())
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/approvals/{approval_id}", status_code=status.HTTP_204_NO_CONTENT)
async def answer_approval(session: Session, approval_id: str, body: ApprovalAnswer) -> Response:
    data_or_raise(await session.answer_approval(approval_id, body.approved))
    return Response(status_code=status.HTTP_204_NO_CONTENT)
