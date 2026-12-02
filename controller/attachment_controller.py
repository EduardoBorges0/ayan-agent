from fastapi import APIRouter, status

from controller.dependencies import Session
from controller.errors import data_or_raise
from data.model.session_model import AttachmentCreated, AttachmentIndexed, AttachmentUpload
from service.knowledge_service import KnowledgeService

router = APIRouter()


@router.post("", status_code=status.HTTP_201_CREATED, response_model=AttachmentCreated)
async def upload_attachment(session: Session, body: AttachmentUpload):
    return data_or_raise(await session.upload_attachment(body.name, body.data))


@router.post("/index", response_model=AttachmentIndexed)
async def index_attachment(body: AttachmentUpload):
    return data_or_raise(await KnowledgeService.index_upload(body.name, body.data))
