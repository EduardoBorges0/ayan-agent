from fastapi import APIRouter, status

from controller.dependencies import IndexApprovals, Session
from controller.errors import data_or_raise
from data.model.session_model import (
    ApprovalAnswer,
    AttachmentCreated,
    AttachmentIndexed,
    AttachmentPath,
    AttachmentUpload,
    IndexPathApproval,
)
from service.knowledge_service import KnowledgeService

router = APIRouter()


@router.post("", status_code=status.HTTP_201_CREATED, response_model=AttachmentCreated)
async def upload_attachment(session: Session, body: AttachmentUpload):
    return data_or_raise(await session.upload_attachment(body.name, body.data))


@router.post("/index", response_model=AttachmentIndexed)
async def index_attachment(body: AttachmentUpload):
    return data_or_raise(await KnowledgeService.index_upload(body.name, body.data))


@router.post("/index-path", status_code=status.HTTP_201_CREATED, response_model=IndexPathApproval)
async def request_attachment_index(approvals: IndexApprovals, body: AttachmentPath):
    return data_or_raise(approvals.request(body.path))


@router.post("/index-path/{approval_id}", response_model=AttachmentIndexed | None)
async def answer_attachment_index(approvals: IndexApprovals, approval_id: str, body: ApprovalAnswer):
    return data_or_raise(await approvals.answer(approval_id, body.approved))
