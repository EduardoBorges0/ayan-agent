import httpx

from load_env import AYAN_OLLAMA_NUM_CTX

# Registo público de onde o Ollama descarrega os modelos (só leitura de manifestos).
OLLAMA_REGISTRY_URL = "https://registry.ollama.ai"

_API_TIMEOUT = httpx.Timeout(10.0)
# Um download grande pode ficar minutos entre linhas de progresso enquanto verifica camadas.
_PULL_TIMEOUT = httpx.Timeout(10.0, read=600.0)


def new_ollama_client(base_url: str, *, pulling: bool = False) -> httpx.AsyncClient:
    """Cliente da API nativa do Ollama (/api/...), que dá tamanhos, capacidades e downloads."""
    return httpx.AsyncClient(base_url=base_url, timeout=_PULL_TIMEOUT if pulling else _API_TIMEOUT)


def new_registry_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=OLLAMA_REGISTRY_URL, timeout=_API_TIMEOUT)


def ollama_context_options() -> dict[str, int]:
    return {"num_ctx": AYAN_OLLAMA_NUM_CTX} if AYAN_OLLAMA_NUM_CTX > 0 else {}
