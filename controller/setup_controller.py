from fastapi import APIRouter

from controller.dependencies import Session
from controller.errors import data_or_raise
from data.model.setup_model import (
    AzureDocumentSetupRequest,
    AzureDocumentStatus,
    ModelList,
    ModelsRequest,
    PineconeSetupRequest,
    PineconeStatus,
    SetupRequest,
    SetupStatus,
)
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


@router.get("/pinecone", response_model=PineconeStatus)
def get_pinecone_setup():
    return SetupService.pinecone_status()


@router.put("/pinecone", response_model=PineconeStatus)
async def save_pinecone_setup(body: PineconeSetupRequest):
    return data_or_raise(await SetupService.save_pinecone(body.api_key, body.index))


@router.get("/azure-document", response_model=AzureDocumentStatus)
def get_azure_document_setup():
    return SetupService.azure_document_status()


@router.put("/azure-document", response_model=AzureDocumentStatus)
def save_azure_document_setup(body: AzureDocumentSetupRequest):
    return data_or_raise(SetupService.save_azure_document(body.endpoint, body.api_key))
