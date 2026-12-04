import asyncio
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware

from controller.attachment_controller import router as attachment_router
from controller.chat_controller import router as chat_router
from controller.conversation_controller import router as conversation_router
from controller.dependencies import require_token
from controller.document_download_controller import router as document_download_router
from controller.errors import ApiError, error_response, handle_api_error, handle_validation_error
from controller.event_controller import router as event_router
from controller.health_controller import router as health_router
from controller.memory_controller import router as memory_router
from controller.ollama_controller import router as ollama_router
from controller.personality_controller import router as personality_router
from controller.session_controller import router as session_router
from controller.setup_controller import router as setup_router
from data.model.error_model import ErrorResponse
from load_env import APPROVAL_TIMEOUT_SECONDS, AYAN_API_TOKEN, CORS_ORIGINS, LOG_LEVEL
from service.credentials_service import CredentialsService
from service.event_service import EventService
from service.index_approval_service import IndexApprovalService
from service.ollama_runtime_service import OllamaRuntimeService
from service.session_service import SessionService
from utils.logging_config import configure_logging, request_id_ctx

MIN_API_TOKEN_LENGTH = 32

configure_logging(LOG_LEVEL)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if len(AYAN_API_TOKEN) < MIN_API_TOKEN_LENGTH:
        raise RuntimeError(f"Defina AYAN_API_TOKEN com pelo menos {MIN_API_TOKEN_LENGTH} caracteres.")
    app.state.api_token = AYAN_API_TOKEN
    app.state.events = EventService()
    app.state.index_approvals = IndexApprovalService()
    app.state.session = SessionService(app.state.events.emit, max(1, APPROVAL_TIMEOUT_SECONDS))
    # Com o Ollama escolhido, arranca-o já em segundo plano: a primeira mensagem não espera por ele.
    boot = asyncio.create_task(_boot_ollama())
    try:
        yield
    finally:
        boot.cancel()
        await app.state.session.close()


async def _boot_ollama() -> None:
    if CredentialsService.get_provider() != "ollama":
        return
    # Arranca o Ollama e já carrega o modelo: a primeira mensagem não espera ~9 s por ele.
    await OllamaRuntimeService.warm_up(CredentialsService.get_ollama_url(), CredentialsService.get_model())


app = FastAPI(title="Ayan API", lifespan=lifespan)
app.add_exception_handler(ApiError, handle_api_error)
app.add_exception_handler(RequestValidationError, handle_validation_error)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = str(uuid.uuid4())
    token = request_id_ctx.set(request_id)
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Erro não tratado em %s %s", request.method, request.url.path)
        response = error_response("unexpected_error")
    finally:
        request_id_ctx.reset(token)
    response.headers["X-Request-ID"] = request_id
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)

protected = [Depends(require_token)]

api_router = APIRouter(prefix="/api/v1", responses={"default": {"model": ErrorResponse}})
api_router.include_router(router=health_router, prefix="/health", tags=["health"])
api_router.include_router(router=chat_router, prefix="/chat", tags=["chat"], dependencies=protected)
api_router.include_router(router=setup_router, prefix="/setup", tags=["setup"], dependencies=protected)
api_router.include_router(router=ollama_router, prefix="/setup/ollama", tags=["setup"], dependencies=protected)
api_router.include_router(router=session_router, prefix="/session", tags=["session"], dependencies=protected)
api_router.include_router(router=event_router, prefix="/events", tags=["events"], dependencies=protected)
api_router.include_router(router=attachment_router, prefix="/attachments", tags=["attachments"], dependencies=protected)
api_router.include_router(router=document_download_router, prefix="/documents", tags=["documents"])
api_router.include_router(router=memory_router, prefix="/memories", tags=["memories"], dependencies=protected)
api_router.include_router(
    router=conversation_router, prefix="/conversations", tags=["conversations"], dependencies=protected
)
api_router.include_router(router=personality_router, prefix="/personality", tags=["personality"], dependencies=protected)

app.include_router(api_router)
