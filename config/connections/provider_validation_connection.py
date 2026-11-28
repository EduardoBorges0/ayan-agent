import httpx


def new_validation_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=10, transport=httpx.AsyncHTTPTransport(retries=2))
