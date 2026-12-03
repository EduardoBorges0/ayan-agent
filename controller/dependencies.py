from hmac import compare_digest
from typing import Annotated

from fastapi import Depends, Request, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from controller.errors import ApiError
from service.event_service import EventService
from service.index_approval_service import IndexApprovalService
from service.session_service import SessionService

_bearer = HTTPBearer(auto_error=False)


def require_token(
    request: Request, credentials: HTTPAuthorizationCredentials | None = Security(_bearer)
) -> None:
    expected = request.app.state.api_token.encode()
    if credentials is None or not compare_digest(credentials.credentials.encode(), expected):
        raise ApiError("unauthorized")


def _session(request: Request) -> SessionService:
    return request.app.state.session


def _events(request: Request) -> EventService:
    return request.app.state.events


def _index_approvals(request: Request) -> IndexApprovalService:
    return request.app.state.index_approvals


Session = Annotated[SessionService, Depends(_session)]
Events = Annotated[EventService, Depends(_events)]
IndexApprovals = Annotated[IndexApprovalService, Depends(_index_approvals)]
