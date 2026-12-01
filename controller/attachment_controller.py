from fastapi import APIRouter, status

from controller.dependencies import Session
from controller.errors import data_or_raise
from data.model.session_model import AttachmentCreated, AttachmentUpload

router = APIRouter()


@router.post("", status_code=status.HTTP_201_CREATED, response_model=AttachmentCreated)
async def upload_attachment(session: Session, body: AttachmentUpload):
    return data_or_raise(await session.upload_attachment(body.name, body.data))
