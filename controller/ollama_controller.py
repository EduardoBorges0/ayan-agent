from fastapi import APIRouter, status

from controller.errors import data_or_raise
from data.model.ollama_model import CatalogRequest, OllamaCatalog, OllamaStatus, Pull, PullList, PullRequest
from service.ollama_catalog_service import OllamaCatalogService

router = APIRouter()


@router.post("/status", response_model=OllamaStatus)
async def get_status(body: CatalogRequest):
    return data_or_raise(await OllamaCatalogService.status(body.ollama_url))


@router.post("/start", response_model=OllamaStatus)
async def start(body: CatalogRequest):
    return data_or_raise(await OllamaCatalogService.start(body.ollama_url))


@router.post("/catalog", response_model=OllamaCatalog)
async def get_catalog(body: CatalogRequest):
    return data_or_raise(await OllamaCatalogService.catalog(body.ollama_url))


@router.post("/pulls", response_model=Pull, status_code=status.HTTP_202_ACCEPTED)
async def start_pull(body: PullRequest):
    # Tem de ser async: arranca uma tarefa no event loop. Uma rota "def" corre numa thread sem loop.
    return data_or_raise(OllamaCatalogService.start_pull(body.model, body.ollama_url))


@router.get("/pulls", response_model=PullList)
def list_pulls():
    return {"pulls": data_or_raise(OllamaCatalogService.pulls())}
