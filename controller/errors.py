from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from data.model.error_model import ErrorDetail, ErrorResponse

_PROVIDER_UNAVAILABLE = "Não foi possível contactar o fornecedor para validar a chave. Tente novamente."

ERRORS: dict[str, tuple[int, str]] = {
    "unauthorized": (401, "Token de acesso inválido ou em falta."),
    "memory_not_found": (404, "Não existe nenhuma memória com esse número."),
    "conversation_not_found": (404, "Esta conversa já não existe."),
    "session_busy": (409, "A sessão está ocupada. Tente novamente daqui a pouco."),
    "turn_in_progress": (409, "Já existe uma resposta em curso."),
    "approval_expired": (409, "Este pedido de aprovação já não está ativo."),
    "setup_required": (412, "Configure o provedor de IA e o modelo antes de continuar."),
    "ollama_not_installed": (412, "O Ollama não está instalado neste computador."),
    "invalid_ollama_url": (422, "Endereço do Ollama inválido. Use http://host:porta."),
    "model_not_offered": (422, "Este modelo não está na lista de modelos para descarregar."),
    "invalid_input": (422, "Pedido inválido."),
    "invalid_message": (422, "Mensagem vazia ou demasiado longa."),
    "invalid_attachment": (422, "Anexo inválido."),
    "invalid_azure_document_endpoint": (422, "Informe o endpoint HTTPS do recurso Azure Document Intelligence."),
    "azure_document_key_required": (422, "Informe a chave do recurso Azure Document Intelligence."),
    "document_download_unavailable": (404, "O arquivo de extração ou o link expirou ou está indisponível."),
    "document_download_busy": (429, "Há muitos downloads pendentes. Tente novamente daqui a pouco."),
    "invalid_pinecone_key": (422, "Indique uma chave de API válida do Pinecone."),
    "invalid_pinecone_index": (422, "Use um índice Pinecone com embeddings integrados e campo chunk_text."),
    "pinecone_setup_required": (412, "Configure a chave e o índice do Pinecone."),
    "document_text_unavailable": (422, "O arquivo precisa ter texto extraível."),
    "invalid_local_document_path": (422, "Informe o caminho absoluto do arquivo no computador do backend."),
    "index_approvals_busy": (429, "Há muitos pedidos de leitura pendentes. Aguarde e tente novamente."),
    "local_document_unavailable": (404, "O backend não conseguiu acessar o arquivo indicado."),
    "pinecone_unavailable": (502, "O Pinecone não aceitou o pedido. Confira a configuração e tente novamente."),
    "invalid_workspace": (422, "Pasta de trabalho inválida."),
    "invalid_model": (422, "O modelo indicado não está disponível nesta conta."),
    "model_required": (422, "Indique o modelo a usar."),
    "invalid_key": (422, "O fornecedor rejeitou a chave indicada."),
    "empty_personality": (422, "A personalidade não pode ficar vazia."),
    "personality_too_long": (422, "A personalidade é demasiado longa."),
    "last_message_not_from_user": (422, "A última mensagem tem de ser do utilizador."),
    "llm_auth_failed": (502, "A OpenAI rejeitou a chave API."),
    "llm_unavailable": (502, "O serviço de IA está indisponível. Tente novamente mais tarde."),
    "empty_reply": (502, "O serviço de IA não devolveu resposta."),
    "ollama_unavailable": (502, "Não foi possível contactar o Ollama. Confirme que está a correr."),
    "ollama_start_failed": (502, "O Ollama está instalado mas não arrancou. Veja o ficheiro ollama.log."),
    "tmdb_unavailable": (502, _PROVIDER_UNAVAILABLE),
    "lastfm_unavailable": (502, _PROVIDER_UNAVAILABLE),
    "serpapi_unavailable": (502, _PROVIDER_UNAVAILABLE),
    "personality_unreadable": (500, "Não foi possível ler a personalidade."),
    "personality_not_saved": (500, "Não foi possível guardar a personalidade."),
    "unexpected_error": (500, "Erro interno do servidor."),
}


class ApiError(Exception):
    def __init__(self, code: str, provider: str | None = None):
        super().__init__(code)
        self.code = code
        self.provider = provider


def data_or_raise(result: dict):
    if not result["success"]:
        raise ApiError(result["error"], result.get("provider"))
    return result["data"]


def error_response(code: str, provider: str | None = None) -> JSONResponse:
    status_code, message = ERRORS[code]
    body = ErrorResponse(error=ErrorDetail(code=code, message=message, provider=provider))
    return JSONResponse(status_code=status_code, content=body.model_dump(exclude_none=True))


async def handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
    return error_response(exc.code, exc.provider)


async def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    code = next((error["type"] for error in exc.errors() if error["type"] in ERRORS), "invalid_input")
    return error_response(code)
