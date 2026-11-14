import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from mcp_servers.outfit_mcp.data.gateway import photo_gateway
from mcp_servers.outfit_mcp.data.gateway.garment_detection_gateway import GarmentDetectionGateway
from mcp_servers.outfit_mcp.data.gateway.photo_gateway import PhotoGateway
from mcp_servers.outfit_mcp.data.gateway.serpapi.authentication_gateway import AuthenticationGateway
from mcp_servers.outfit_mcp.data.gateway.serpapi.garment_image_gateway import GarmentImageGateway
from mcp_servers.outfit_mcp.data.gateway.serpapi.product_match_gateway import ProductMatchGateway
from mcp_servers.outfit_mcp.data.model.outfit_errors import (
    NoGarmentsError,
    PhotoError,
    ProviderRejectedError,
    ProviderUnavailableError,
)

VISION = "mcp_servers.outfit_mcp.data.gateway.garment_detection_gateway.OpenAIVisionConnect"
IMAGE_CONNECT = "mcp_servers.outfit_mcp.data.gateway.serpapi.garment_image_gateway.SerpApiConnect"
MATCH_CONNECT = "mcp_servers.outfit_mcp.data.gateway.serpapi.product_match_gateway.SerpApiConnect"
AUTH_CONNECT = "mcp_servers.outfit_mcp.data.gateway.serpapi.authentication_gateway.SerpApiConnect"


# --- Foto ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_photo_is_read_from_an_absolute_path():
    with tempfile.TemporaryDirectory() as folder:
        photo = Path(folder) / "look.JPG"
        photo.write_bytes(b"conteudo")

        assert await PhotoGateway.read(str(photo)) == b"conteudo"
        assert await PhotoGateway.read(f'  "{photo}"  ') == b"conteudo"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["", "   ", "foto.jpg", "pasta/foto.jpg"])
async def test_empty_or_relative_paths_are_rejected(path):
    with pytest.raises(PhotoError):
        await PhotoGateway.read(path)


@pytest.mark.asyncio
async def test_unsupported_extension_missing_file_and_folders_are_rejected():
    with tempfile.TemporaryDirectory() as folder:
        document = Path(folder) / "nota.txt"
        document.write_text("x")
        folder_named_like_photo = Path(folder) / "pasta.jpg"
        folder_named_like_photo.mkdir()

        for path, expected in [
            (document, "Formato não suportado"),
            (Path(folder) / "nao-existe.jpg", "não existe"),
            (folder_named_like_photo, "não é um ficheiro"),
        ]:
            with pytest.raises(PhotoError) as raised:
                await PhotoGateway.read(str(path))
            assert expected in raised.value.reason


@pytest.mark.asyncio
async def test_photo_larger_than_the_limit_is_rejected():
    with tempfile.TemporaryDirectory() as folder:
        photo = Path(folder) / "grande.png"
        photo.write_bytes(b"x" * 10)

        with patch.object(photo_gateway, "MAX_PHOTO_BYTES", 5):
            with pytest.raises(PhotoError) as raised:
                await PhotoGateway.read(str(photo))

    assert "demasiado grande" in raised.value.reason


# --- Deteção de peças (OpenAI) ------------------------------------------------------------------


def _completion(content=None, refusal=None) -> dict:
    return {"choices": [{"message": {"content": content, "refusal": refusal}}]}


def _garments_json(*items) -> str:
    return json.dumps({"garments": list(items)})


GARMENT = {
    "category": "camiseta",
    "description": "  Camiseta branca de algodão  ",
    "box": {"left": 0.2, "top": 0.1, "right": 0.6, "bottom": 0.5},
}


@pytest.mark.asyncio
@patch(VISION)
async def test_detection_sends_the_photo_as_data_url_with_a_strict_schema_and_maps_boxes(mock_vision):
    mock_vision.chat_completion = AsyncMock(return_value=_completion(_garments_json(GARMENT)))

    detections = await GarmentDetectionGateway.detect(b"\xff\xd8jpeg", 4)

    [detection] = detections
    assert detection.category == "camiseta"
    assert detection.description == "Camiseta branca de algodão"
    assert (detection.box.left, detection.box.top, detection.box.right, detection.box.bottom) == (0.2, 0.1, 0.6, 0.5)
    payload = mock_vision.chat_completion.call_args.args[0]
    image_part = payload["messages"][1]["content"][1]
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert "4" in payload["messages"][1]["content"][0]["text"]


@pytest.mark.asyncio
@patch(VISION)
async def test_malformed_items_are_skipped_and_unknown_category_becomes_other(mock_vision):
    items = [
        "texto",
        {"category": "casaco", "description": "x", "box": {"left": 0, "top": 0, "right": "um"}},
        {"category": "casaco", "description": "x", "box": {"left": True, "top": 0, "right": 1, "bottom": 1}},
        {"description": "sem categoria", "box": {"left": 0, "top": 0, "right": 1, "bottom": 1}},
    ]
    mock_vision.chat_completion = AsyncMock(return_value=_completion(_garments_json(*items)))

    detections = await GarmentDetectionGateway.detect(b"x", 4)

    assert [detection.category for detection in detections] == ["outro"]


@pytest.mark.asyncio
@patch(VISION)
async def test_a_model_refusal_means_no_garments(mock_vision):
    mock_vision.chat_completion = AsyncMock(return_value=_completion(refusal="Não posso ajudar."))

    with pytest.raises(NoGarmentsError):
        await GarmentDetectionGateway.detect(b"x", 4)


@pytest.mark.asyncio
@patch(VISION)
@pytest.mark.parametrize(
    "body",
    [{}, {"choices": []}, _completion(None), _completion("não é json"), _completion('{"outra": 1}'), _completion("[]")],
)
async def test_unusable_model_responses_are_reported_as_unavailable(mock_vision, body):
    mock_vision.chat_completion = AsyncMock(return_value=body)

    with pytest.raises(ProviderUnavailableError):
        await GarmentDetectionGateway.detect(b"x", 4)


# --- SerpApi ------------------------------------------------------------------------------------


@pytest.mark.asyncio
@patch(IMAGE_CONNECT)
async def test_upload_returns_the_image_id_and_posts_the_crop_as_multipart(mock_connect):
    mock_connect.request = AsyncMock(return_value={"message": "ok", "image_id": "img-1"})

    assert await GarmentImageGateway.upload(b"jpeg") == "img-1"

    args, kwargs = mock_connect.request.call_args
    assert args[0] == "POST" and args[1].endswith("/image")
    assert kwargs["files"]["image"] == ("peca.jpg", b"jpeg", "image/jpeg")


@pytest.mark.asyncio
@patch(IMAGE_CONNECT)
@pytest.mark.parametrize("payload", [None, {}, {"image_id": ""}, {"image_id": 5}])
async def test_upload_without_an_image_id_is_unavailable(mock_connect, payload):
    mock_connect.request = AsyncMock(return_value=payload)

    with pytest.raises(ProviderUnavailableError):
        await GarmentImageGateway.upload(b"jpeg")


@pytest.mark.asyncio
@patch(MATCH_CONNECT)
async def test_search_uses_lens_visual_matches_with_the_image_id_and_maps_results(mock_connect):
    mock_connect.request = AsyncMock(return_value={"visual_matches": [
        {
            "title": "Camiseta Básica Branca",
            "link": "https://loja.example/camiseta",
            "source": "Loja",
            "price": {"value": "R$ 49,90", "extracted_value": 49.9},
            "in_stock": True,
            "thumbnail": "https://img.example/t.jpg",  # ignorados: só nome, site e link são entregues
        },
        {"title": "Sem preço", "link": "javascript:alert(1)", "thumbnail": "data:image/png;base64,xx"},
        {"link": "https://sem-titulo.example"},
        "lixo",
    ]})

    matches = await ProductMatchGateway.search_by_image("img-1", "pt-BR", 5)

    params = mock_connect.request.call_args.kwargs["params"]
    assert params == {"engine": "google_lens", "type": "visual_matches", "image_id": "img-1", "hl": "pt-BR"}
    assert [match.title for match in matches] == ["Camiseta Básica Branca", "Sem preço"]
    assert (matches[0].link, matches[0].source) == ("https://loja.example/camiseta", "Loja")
    assert not hasattr(matches[0], "thumbnail") and not hasattr(matches[0], "price")
    assert matches[1].link is None and matches[1].source is None


@pytest.mark.asyncio
@patch(MATCH_CONNECT)
async def test_search_respects_the_limit_omits_hl_when_absent_and_handles_no_results(mock_connect):
    mock_connect.request = AsyncMock(return_value={"visual_matches": [{"title": f"Peça {n}"} for n in range(8)]})

    matches = await ProductMatchGateway.search_by_image("img-1", None, 3)

    assert len(matches) == 3
    assert "hl" not in mock_connect.request.call_args.kwargs["params"]

    mock_connect.request = AsyncMock(return_value=None)
    assert await ProductMatchGateway.search_by_image("img-1", None, 3) == []


@pytest.mark.asyncio
@patch(AUTH_CONNECT)
async def test_valid_key_is_accepted_and_the_connection_is_closed(mock_connect):
    mock_connect.request = AsyncMock(return_value={"plan_name": "Free"})
    mock_connect.close = AsyncMock()

    assert await AuthenticationGateway.is_key_valid("chave") is True

    assert mock_connect.request.call_args.kwargs["api_key"] == "chave"
    mock_connect.close.assert_awaited_once()


@pytest.mark.asyncio
@patch(AUTH_CONNECT)
async def test_rejected_key_is_false_but_other_failures_propagate(mock_connect):
    mock_connect.close = AsyncMock()
    mock_connect.request = AsyncMock(side_effect=ProviderRejectedError("serpapi", "invalid_api_key", "Invalid API key"))
    assert await AuthenticationGateway.is_key_valid("chave") is False

    mock_connect.request = AsyncMock(side_effect=ProviderRejectedError("serpapi", "rate_limited", "limite"))
    with pytest.raises(ProviderRejectedError):
        await AuthenticationGateway.is_key_valid("chave")

    mock_connect.request = AsyncMock(side_effect=ProviderUnavailableError("serpapi", "falha de rede"))
    with pytest.raises(ProviderUnavailableError):
        await AuthenticationGateway.is_key_valid("chave")
