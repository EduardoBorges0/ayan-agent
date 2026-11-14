import asyncio
import io
import os
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image

from mcp_servers.outfit_mcp.data.model.outfit_errors import (
    NoGarmentsError,
    PhotoError,
    ProviderRejectedError,
    ProviderUnavailableError,
)
from mcp_servers.outfit_mcp.data.model.outfit_model import BoundingBox, Garment, GarmentDetection, ProductMatch
from mcp_servers.outfit_mcp.load_env import CROP_MAX_BYTES, MAX_PIECES, SEARCH_CONCURRENCY
from mcp_servers.outfit_mcp.service import garment_service
from mcp_servers.outfit_mcp.service.credentials_service import CredentialsService
from mcp_servers.outfit_mcp.service.garment_service import GarmentService
from mcp_servers.outfit_mcp.service.outfit_search_service import OutfitSearchService

DETECTION = "mcp_servers.outfit_mcp.service.garment_service.GarmentDetectionGateway"
SEARCH = "mcp_servers.outfit_mcp.service.outfit_search_service"
AUTH_GATEWAY = "mcp_servers.outfit_mcp.service.credentials_service.AuthenticationGateway"


def _jpeg(width: int, height: int, color=(200, 30, 30), **save_options) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="JPEG", **save_options)
    return buffer.getvalue()


def _detection(left, top, right, bottom, category="camiseta") -> GarmentDetection:
    return GarmentDetection(category, f"peça {category}", BoundingBox(left, top, right, bottom))


# --- Peças: abrir a foto e recortar --------------------------------------------------------------


def test_exif_orientation_is_applied_when_opening_a_photo():
    exif = Image.Exif()
    exif[0x0112] = 6  # rodada 90°: fotos de telemóvel
    photo = _jpeg(800, 400, exif=exif)

    assert garment_service._open_photo(photo).size == (400, 800)


def test_transparent_png_is_flattened_on_white():
    buffer = io.BytesIO()
    Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(buffer, format="PNG")

    image = garment_service._open_photo(buffer.getvalue())

    assert image.mode == "RGB" and image.getpixel((5, 5)) == (255, 255, 255)


@pytest.mark.parametrize("data", [b"", b"nao sou imagem", b"\xff\xd8\xff truncado"])
def test_invalid_image_bytes_are_a_photo_error(data):
    with pytest.raises(PhotoError):
        garment_service._open_photo(data)


def test_crop_is_padded_and_clamped_to_the_photo():
    box = BoundingBox(0.0, 0.5, 0.5, 1.0)

    left, top, right, bottom = garment_service._pixel_box(box, 1000, 1000)

    assert (left, bottom, right) == (0, 1000, 530)
    assert top == 470


@pytest.mark.parametrize(
    "box",
    [
        BoundingBox(0.6, 0.1, 0.4, 0.5),  # invertida
        BoundingBox(0.1, 0.1, 0.1, 0.5),  # sem largura
        BoundingBox(10, 20, 300, 400),  # em píxeis em vez de frações
        BoundingBox(0.1, 0.1, 0.12, 0.12),  # demasiado pequena
    ],
)
def test_unusable_boxes_are_discarded(box):
    assert garment_service._pixel_box(box, 1000, 1000) is None


def test_boxes_slightly_outside_the_photo_are_clamped():
    assert garment_service._pixel_box(BoundingBox(-0.01, 0.0, 1.01, 1.0), 1000, 1000) == (0, 0, 1000, 1000)


def test_noisy_crop_is_compressed_below_the_upload_limit():
    noise = Image.frombytes("RGB", (1500, 1500), os.urandom(1500 * 1500 * 3))

    data = garment_service._encode_crop(noise)

    assert len(data) <= CROP_MAX_BYTES
    assert Image.open(io.BytesIO(data)).format == "JPEG"


@pytest.mark.asyncio
@patch(DETECTION)
async def test_detect_garments_returns_a_jpeg_crop_of_each_valid_box(mock_detection):
    mock_detection.detect = AsyncMock(return_value=[
        _detection(0.0, 0.0, 0.5, 0.5, "camiseta"),
        _detection(0.5, 0.5, 1.0, 1.0, "calçado"),
        _detection(0.9, 0.9, 0.2, 0.2, "casaco"),  # inválida: ignorada
    ])

    garments = await GarmentService.detect_garments(_jpeg(1000, 800))

    assert [garment.category for garment in garments] == ["camiseta", "calçado"]
    first = Image.open(io.BytesIO(garments[0].image))
    assert first.format == "JPEG" and first.size == (530, 424)
    assert mock_detection.detect.call_args.args[1] == MAX_PIECES


@pytest.mark.asyncio
@patch(DETECTION)
async def test_detect_garments_sends_a_downscaled_photo_to_the_model(mock_detection):
    mock_detection.detect = AsyncMock(return_value=[_detection(0.0, 0.0, 1.0, 1.0)])

    await GarmentService.detect_garments(_jpeg(3000, 2000))

    sent = Image.open(io.BytesIO(mock_detection.detect.call_args.args[0]))
    assert max(sent.size) == garment_service.DETECTION_MAX_SIDE


@pytest.mark.asyncio
@patch(DETECTION)
async def test_detect_garments_keeps_at_most_the_maximum_number_of_pieces(mock_detection):
    mock_detection.detect = AsyncMock(return_value=[_detection(0.0, 0.0, 1.0, 1.0) for _ in range(MAX_PIECES + 3)])

    assert len(await GarmentService.detect_garments(_jpeg(500, 500))) == MAX_PIECES


@pytest.mark.asyncio
@patch(DETECTION)
async def test_no_detections_or_only_unusable_boxes_means_no_garments(mock_detection):
    mock_detection.detect = AsyncMock(return_value=[])
    with pytest.raises(NoGarmentsError):
        await GarmentService.detect_garments(_jpeg(500, 500))

    mock_detection.detect = AsyncMock(return_value=[_detection(0.9, 0.9, 0.2, 0.2)])
    with pytest.raises(NoGarmentsError) as raised:
        await GarmentService.detect_garments(_jpeg(500, 500))
    assert "inválidas" in raised.value.detail


@pytest.mark.asyncio
@patch(DETECTION)
async def test_invalid_photo_never_reaches_the_model(mock_detection):
    mock_detection.detect = AsyncMock()

    with pytest.raises(PhotoError):
        await GarmentService.detect_garments(b"nao sou imagem")

    mock_detection.detect.assert_not_called()


# --- Pesquisa por peça ---------------------------------------------------------------------------


def _garments(count: int = 2) -> list[Garment]:
    return [Garment(f"categoria{n}", f"descrição {n}", f"jpeg{n}".encode()) for n in range(count)]


def _patched_search(garments, upload=None, search=None):
    return (
        patch(f"{SEARCH}.PhotoGateway", read=AsyncMock(return_value=b"foto")),
        patch(f"{SEARCH}.GarmentService", detect_garments=AsyncMock(return_value=garments)),
        patch(f"{SEARCH}.GarmentImageGateway", upload=upload or AsyncMock(side_effect=lambda image: f"id-{image.decode()}")),
        patch(f"{SEARCH}.ProductMatchGateway", search_by_image=search or AsyncMock(return_value=[ProductMatch(title="Camiseta")])),
    )


@pytest.mark.asyncio
async def test_each_piece_is_uploaded_and_searched_with_its_own_image_id():
    photo, garment_service_, images, matches = _patched_search(_garments())
    with photo as mock_photo, garment_service_, images as mock_images, matches as mock_matches:
        result = await OutfitSearchService.search_pieces("C:\\fotos\\look.jpg", max_matches=3, language="pt")

    assert result["success"] is True
    pieces = result["data"].pieces
    assert [piece.category for piece in pieces] == ["categoria0", "categoria1"]
    assert pieces[0].matches[0].title == "Camiseta" and pieces[0].error is None
    mock_photo.read.assert_awaited_once_with("C:\\fotos\\look.jpg")
    assert [call.args[0] for call in mock_images.upload.await_args_list] == [b"jpeg0", b"jpeg1"]
    assert sorted(call.args for call in mock_matches.search_by_image.await_args_list) == [("id-jpeg0", "pt", 3), ("id-jpeg1", "pt", 3)]


@pytest.mark.asyncio
async def test_a_failing_piece_keeps_its_error_while_the_others_succeed():
    async def search(image_id, language, limit):
        if image_id == "id-jpeg0":
            raise ProviderUnavailableError("serpapi", "falha de rede (ConnectError)")
        return [ProductMatch(title="Calça")]

    photo, garment_service_, images, matches = _patched_search(_garments(), search=AsyncMock(side_effect=search))
    with photo, garment_service_, images, matches:
        result = await OutfitSearchService.search_pieces("C:\\look.jpg")

    first, second = result["data"].pieces
    assert first.matches == [] and "ConnectError" in first.error
    assert second.matches[0].title == "Calça" and second.error is None


@pytest.mark.asyncio
async def test_when_every_piece_fails_the_whole_request_fails():
    search = AsyncMock(side_effect=ProviderUnavailableError("serpapi", "resposta HTTP 503"))
    photo, garment_service_, images, matches = _patched_search(_garments(), search=search)
    with photo, garment_service_, images, matches:
        result = await OutfitSearchService.search_pieces("C:\\look.jpg")

    assert result == {"success": False, "error": "unavailable", "detail": "serpapi: resposta HTTP 503"}


@pytest.mark.asyncio
async def test_a_rejected_serpapi_key_fails_the_whole_request_even_if_other_pieces_worked():
    async def upload(image):
        if image == b"jpeg0":
            raise ProviderRejectedError("serpapi", "invalid_api_key", "Invalid API key")
        return "id-ok"

    photo, garment_service_, images, matches = _patched_search(_garments(), upload=AsyncMock(side_effect=upload))
    with photo, garment_service_, images, matches:
        result = await OutfitSearchService.search_pieces("C:\\look.jpg")

    assert result == {"success": False, "error": "serpapi_key_rejected"}


@pytest.mark.asyncio
async def test_rate_limit_on_one_piece_is_reported_on_that_piece_only():
    async def search(image_id, language, limit):
        if image_id == "id-jpeg1":
            raise ProviderRejectedError("serpapi", "rate_limited", "sem pesquisas")
        return [ProductMatch(title="Saia")]

    photo, garment_service_, images, matches = _patched_search(_garments(), search=AsyncMock(side_effect=search))
    with photo, garment_service_, images, matches:
        result = await OutfitSearchService.search_pieces("C:\\look.jpg")

    first, second = result["data"].pieces
    assert first.error is None and "limitou" in second.error


@pytest.mark.asyncio
async def test_searches_run_in_parallel_but_never_above_the_concurrency_limit():
    running = 0
    peak = 0

    async def search(image_id, language, limit):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return []

    photo, garment_service_, images, matches = _patched_search(_garments(6), search=AsyncMock(side_effect=search))
    with photo, garment_service_, images, matches:
        result = await OutfitSearchService.search_pieces("C:\\look.jpg")

    assert result["success"] is True
    assert 1 < peak <= SEARCH_CONCURRENCY


@pytest.mark.asyncio
async def test_pieces_that_do_not_finish_in_time_keep_an_error_while_finished_ones_keep_results():
    async def search(image_id, language, limit):
        if image_id == "id-jpeg1":
            await asyncio.sleep(5)
        return [ProductMatch(title="Camiseta")]

    photo, garment_service_, images, matches = _patched_search(_garments(), search=AsyncMock(side_effect=search))
    with photo, garment_service_, images, matches, patch(f"{SEARCH}.TIME_BUDGET_SECONDS", 0.2):
        result = await asyncio.wait_for(OutfitSearchService.search_pieces("C:\\look.jpg"), 2)

    first, second = result["data"].pieces
    assert first.matches[0].title == "Camiseta" and first.error is None
    assert second.matches == [] and "tempo esgotado" in second.error


@pytest.mark.asyncio
async def test_when_no_piece_finishes_in_time_the_request_is_unavailable():
    async def search(image_id, language, limit):
        await asyncio.sleep(5)

    photo, garment_service_, images, matches = _patched_search(_garments(), search=AsyncMock(side_effect=search))
    with photo, garment_service_, images, matches, patch(f"{SEARCH}.TIME_BUDGET_SECONDS", 0.1):
        result = await asyncio.wait_for(OutfitSearchService.search_pieces("C:\\look.jpg"), 2)

    assert result == {"success": False, "error": "unavailable", "detail": "serpapi: tempo esgotado"}


@pytest.mark.asyncio
async def test_a_photo_analysis_that_takes_too_long_is_unavailable():
    async def slow_detection(photo):
        await asyncio.sleep(5)

    with patch(f"{SEARCH}.PhotoGateway", read=AsyncMock(return_value=b"foto")), patch(
        f"{SEARCH}.GarmentService", detect_garments=AsyncMock(side_effect=slow_detection)
    ), patch(f"{SEARCH}.TIME_BUDGET_SECONDS", 0.1):
        result = await asyncio.wait_for(OutfitSearchService.search_pieces("C:\\look.jpg"), 2)

    assert result == {"success": False, "error": "unavailable", "detail": "openai: tempo esgotado a analisar a foto"}


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [{"max_matches": 0}, {"max_matches": 11}, {"language": "português"}, {"language": "p1"}])
async def test_invalid_arguments_are_rejected_before_touching_the_photo(arguments):
    photo, garment_service_, images, matches = _patched_search(_garments())
    with photo as mock_photo, garment_service_, images, matches:
        result = await OutfitSearchService.search_pieces("C:\\look.jpg", **arguments)

    assert result["error"] == "invalid_input"
    mock_photo.read.assert_not_called()


@pytest.mark.asyncio
async def test_domain_errors_are_translated_to_error_codes():
    cases = [
        (PhotoError("A foto não existe nesse caminho."), {"error": "invalid_photo", "detail": "A foto não existe nesse caminho."}),
        (NoGarmentsError(), {"error": "no_garments", "detail": None}),
        (ProviderRejectedError("openai", "invalid_api_key", ""), {"error": "openai_key_rejected"}),
        (ProviderRejectedError("openai", "api_error", "image_url não suportado"), {"error": "vision_failed", "detail": "image_url não suportado"}),
        (ProviderRejectedError("openai", "rate_limited", "Quota"), {"error": "rate_limited", "detail": "Quota"}),
        (ProviderUnavailableError("openai", "falha de rede"), {"error": "unavailable", "detail": "openai: falha de rede"}),
    ]
    for exc, expected in cases:
        with patch(f"{SEARCH}.PhotoGateway", read=AsyncMock(return_value=b"foto")), patch(
            f"{SEARCH}.GarmentService", detect_garments=AsyncMock(side_effect=exc)
        ):
            result = await OutfitSearchService.search_pieces("C:\\look.jpg")

        assert result == {"success": False, **expected}


# --- Credenciais ---------------------------------------------------------------------------------


@pytest.mark.asyncio
@patch(AUTH_GATEWAY)
async def test_validate_key_trims_and_accepts_a_valid_key(mock_gateway):
    mock_gateway.is_key_valid = AsyncMock(return_value=True)

    assert await CredentialsService.validate_key("  chave  ") == {"success": True, "data": "chave"}
    mock_gateway.is_key_valid.assert_awaited_once_with("chave")


@pytest.mark.asyncio
@patch(AUTH_GATEWAY)
async def test_validate_key_reports_empty_invalid_and_unreachable(mock_gateway):
    assert (await CredentialsService.validate_key("   "))["error"] == "empty_key"

    mock_gateway.is_key_valid = AsyncMock(return_value=False)
    assert (await CredentialsService.validate_key("x"))["error"] == "invalid_key"

    mock_gateway.is_key_valid = AsyncMock(side_effect=ProviderUnavailableError("serpapi", "falha de rede"))
    assert await CredentialsService.validate_key("x") == {
        "success": False, "error": "serpapi_unavailable", "detail": "falha de rede",
    }

    mock_gateway.is_key_valid = AsyncMock(side_effect=ProviderRejectedError("serpapi", "rate_limited", "limite"))
    assert (await CredentialsService.validate_key("x"))["error"] == "serpapi_unavailable"
