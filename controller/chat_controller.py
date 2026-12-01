from fastapi import APIRouter

from controller.errors import data_or_raise
from data.model.chat_model import ChatRequest, ChatResponse
from service.chat_service import ChatService

router = APIRouter()


@router.post("", response_model=ChatResponse)
async def chat(body: ChatRequest) -> ChatResponse:
    return data_or_raise(await ChatService.reply(body.messages))
