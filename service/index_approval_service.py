from pathlib import Path
from time import monotonic
from uuid import uuid4

from data.gateway.attachment_gateway import LocalDocumentAccessError, parse_local_document_path
from service.knowledge_service import KnowledgeService

_APPROVAL_TTL_SECONDS = 300
_MAX_PENDING_APPROVALS = 64


class IndexApprovalService:
    def __init__(self):
        self._pending: dict[str, tuple[Path, float]] = {}

    def request(self, value: str) -> dict:
        try:
            path = parse_local_document_path(value)
        except LocalDocumentAccessError:
            return {"success": False, "error": "invalid_local_document_path"}
        except ValueError:
            return {"success": False, "error": "invalid_attachment"}
        now = monotonic()
        self._pending = {
            identifier: request for identifier, request in self._pending.items() if request[1] > now
        }
        if len(self._pending) >= _MAX_PENDING_APPROVALS:
            return {"success": False, "error": "index_approvals_busy"}
        identifier = uuid4().hex
        self._pending[identifier] = (path, now + _APPROVAL_TTL_SECONDS)
        return {"success": True, "data": {"id": identifier, "path": str(path)}}

    async def answer(self, identifier: str, approved: bool) -> dict:
        request = self._pending.pop(identifier, None)
        if request is None or request[1] <= monotonic():
            return {"success": False, "error": "approval_expired"}
        if not approved:
            return {"success": True, "data": None}
        return await KnowledgeService.index_path(request[0])
