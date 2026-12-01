from fastapi import APIRouter

from controller.errors import data_or_raise
from data.model.personality_model import Personality
from service.agent.agent_session_service import AgentSessionService

router = APIRouter()


@router.get("", response_model=Personality)
async def get_personality():
    return Personality(text=data_or_raise(await AgentSessionService.get_personality()))


@router.put("", response_model=Personality)
async def update_personality(body: Personality):
    return Personality(text=data_or_raise(await AgentSessionService.update_personality(body.text)))
