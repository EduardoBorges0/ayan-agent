import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from PIL import Image

from mcp_servers.outfit_mcp.config.connections import http_retry, openai_vision_connection, serpapi_connection
from mcp_servers.outfit_mcp.config.connections.openai_vision_connection import OpenAIVisionConnect
from mcp_servers.outfit_mcp.config.connections.serpapi_connection import SerpApiConnect
from mcp_servers.outfit_mcp.service.outfit_search_service import OutfitSearchService

OPENAI_KEY = "chave-openai-123"
SERPAPI_KEY = "chave-serpapi-456"


def _photo_file(folder: str) -> str:
    path = Path(folder) / "look.jpg"
    Image.new("RGB", (1200, 900), (30, 90, 200)).save(path, format="JPEG")
    return str(path)


def _vision_response(garments: list[dict]) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"garments": garments})}}]})


GARMENTS = [
    {"category": "camiseta", "description": "Camiseta azul", "box": {"left": 0.2, "top": 0.1, "right": 0.7, "bottom": 0.5}},
    {"category": "calçado", "description": "Tênis brancos", "box": {"left": 0.3, "top": 0.7, "right": 0.8, "bottom": 0.95}},
]


class _FakeWeb:
    """Simula a OpenAI e a SerpApi ao nível do HTTP e regista o que cada uma recebeu."""

    def __init__(self, search_status: int = 200):
        self.search_status = search_status
        self.openai_requests: list[dict] = []
        self.uploads: list[bytes] = []
        self.searches: list[dict] = []

    def openai(self, request: httpx.Request) -> httpx.Response:
        self.openai_requests.append(json.loads(request.read()))
        return _vision_response(GARMENTS)

    def serpapi(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/image":
            body = request.read()
            self.uploads.append(body)
            return httpx.Response(200, json={"message": "ok", "image_id": f"img-{len(self.uploads)}"})
        self.searches.append(dict(request.url.params))
        if self.search_status != 200:
            return httpx.Response(self.search_status, json={"error": "Your account has run out of searches."})
        return httpx.Response(200, json={"visual_matches": [
            {"title": f"Produto {request.url.params['image_id']}", "link": "https://loja.example/p", "price": {"value": "$20"}},
        ]})


async def _run(web: _FakeWeb, photo_path: str, **arguments):
    with patch.object(serpapi_connection, "SERPAPI_API_KEY", SERPAPI_KEY), patch.object(
        openai_vision_connection, "OPENAI_API_KEY", OPENAI_KEY
    ), patch.object(openai_vision_connection, "OPENAI_MODEL", "modelo-x"), patch.object(
        http_retry, "HTTP_RETRY_BACKOFF_SECONDS", 0
    ), patch.object(
        SerpApiConnect, "_client_instance", return_value=httpx.AsyncClient(transport=httpx.MockTransport(web.serpapi))
    ), patch.object(
        OpenAIVisionConnect, "_client_instance", return_value=httpx.AsyncClient(transport=httpx.MockTransport(web.openai))
    ):
        return await OutfitSearchService.search_pieces(photo_path, **arguments)


@pytest.mark.asyncio
async def test_full_pipeline_from_photo_file_to_matches_per_piece():
    web = _FakeWeb()
    with tempfile.TemporaryDirectory() as folder:
        result = await _run(web, _photo_file(folder), max_matches=2, language="pt-BR")

    assert result["success"] is True
    first, second = result["data"].pieces
    assert (first.category, second.category) == ("camiseta", "calçado")
    assert first.matches[0].title.startswith("Produto img-") and first.matches[0].link == "https://loja.example/p"

    # A foto inteira vai só para a OpenAI, como imagem em data URL.
    [vision_request] = web.openai_requests
    assert vision_request["model"] == "modelo-x" and vision_request["store"] is False
    assert vision_request["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    # Cada peça é enviada à SerpApi como recorte JPEG pequeno, e pesquisada pelo seu image_id.
    assert len(web.uploads) == 2
    assert all(b"JFIF" in body or b"\xff\xd8" in body for body in web.uploads)
    assert all(len(body) < 500 * 1024 for body in web.uploads)
    assert sorted(search["image_id"] for search in web.searches) == ["img-1", "img-2"]
    assert all(search["type"] == "visual_matches" and search["hl"] == "pt-BR" for search in web.searches)


@pytest.mark.asyncio
async def test_pipeline_reports_an_exhausted_serpapi_account_without_leaking_keys():
    web = _FakeWeb(search_status=429)
    with tempfile.TemporaryDirectory() as folder:
        result = await _run(web, _photo_file(folder))

    assert result["success"] is False and result["error"] == "rate_limited"
    assert OPENAI_KEY not in json.dumps(result) and SERPAPI_KEY not in json.dumps(result)


@pytest.mark.asyncio
async def test_pipeline_rejects_a_missing_photo_before_any_network_call():
    web = _FakeWeb()

    with tempfile.TemporaryDirectory() as folder:
        result = await _run(web, str(Path(folder) / "nao-existe" / "look.jpg"))

    assert result["error"] == "invalid_photo"
    assert web.openai_requests == [] and web.uploads == []
