from typing import Annotated

from fastapi import APIRouter, Query

from controller.dependencies import Events
from controller.errors import data_or_raise
from data.model.session_model import EventPage

MAX_POLL_SECONDS = 25
DEFAULT_POLL_SECONDS = 15

router = APIRouter()


@router.get("", response_model=EventPage)
async def read_events(
    events: Events,
    cursor: Annotated[int, Query(ge=0)] = 0,
    timeout: Annotated[float, Query(ge=0, le=MAX_POLL_SECONDS)] = DEFAULT_POLL_SECONDS,
):
    return data_or_raise(await events.read(cursor, timeout))
