from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from controller.dependencies import require_token
from controller.errors import ApiError
from data.model.attachment_model import DownloadRequest, DownloadTicket
from service.document_download_service import issue_download, redeem_download

router = APIRouter()


@router.post("/download", dependencies=[Depends(require_token)], response_model=DownloadTicket)
async def prepare_download(body: DownloadRequest):
    try:
        return {"ticket": issue_download(body.file)}
    except OSError as exc:
        raise ApiError("document_download_unavailable") from exc
    except OverflowError as exc:
        raise ApiError("document_download_busy") from exc


@router.get("/download/{ticket}", response_class=FileResponse)
async def download(ticket: str):
    try:
        path = redeem_download(ticket)
    except OSError as exc:
        raise ApiError("document_download_unavailable") from exc
    return FileResponse(
        path, media_type="text/markdown", filename=path.name,
        headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff"},
    )
