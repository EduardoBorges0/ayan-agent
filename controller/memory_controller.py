from typing import Annotated

from fastapi import APIRouter, Path

from controller.errors import data_or_raise
from data.model.memory_model import Memory, MemoryList
from service.agent.agent_session_service import AgentSessionService

router = APIRouter()


@router.get("", response_model=MemoryList)
async def list_memories():
    return data_or_raise(await AgentSessionService.list_memories())


@router.delete("/{memory_id}", response_model=Memory)
async def forget_memory(memory_id: Annotated[int, Path(gt=0, lt=2**63)]):
    return data_or_raise(await AgentSessionService.forget_memory(memory_id))
