from fastapi import APIRouter

from controller.dependencies import Session
from controller.errors import data_or_raise
from data.model.setup_model import ModelList, ModelsRequest, SetupRequest, SetupStatus
from service.setup_service import SetupService

router = APIRouter()


@router.get("", response_model=SetupStatus)
def get_setup():
    return SetupService.status()


@router.post("/models", response_model=ModelList)
async def list_models(body: ModelsRequest):
    return {"models": data_or_raise(await SetupService.models(body.key, body.provider, body.ollama_url))}


@router.put("", response_model=SetupStatus)
async def save_setup(session: Session, body: SetupRequest):
    return data_or_raise(await session.save_setup(body.model_dump(exclude_none=True)))
