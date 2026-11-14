import asyncio
import io

from PIL import Image, ImageOps, UnidentifiedImageError

from mcp_servers.outfit_mcp.data.gateway.garment_detection_gateway import GarmentDetectionGateway
from mcp_servers.outfit_mcp.data.model.outfit_errors import NoGarmentsError, PhotoError
from mcp_servers.outfit_mcp.data.model.outfit_model import BoundingBox, Garment, GarmentDetection
from mcp_servers.outfit_mcp.load_env import (
    CROP_MAX_BYTES,
    CROP_MAX_SIDE,
    CROP_MIN_SIDE,
    CROP_PADDING,
    DETECTION_MAX_SIDE,
    MAX_PIECES,
)

_BOX_TOLERANCE = 0.02
_DETECTION_QUALITY = 88
_CROP_QUALITIES = (85, 75, 65, 55, 45)
_MIN_RETRY_SIDE = 160


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return image.convert("RGB")


def _open_photo(photo: bytes) -> Image.Image:
    """Abre a foto, corrige a orientação EXIF (fotos de telemóvel) e converte para RGB."""
    try:
        with Image.open(io.BytesIO(photo)) as opened:
            opened.load()
            return _to_rgb(ImageOps.exif_transpose(opened))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        raise PhotoError("O ficheiro não é uma imagem válida (usa JPG, PNG ou WebP).") from None


def _save_jpeg(image: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _shrunk(image: Image.Image, max_side: int) -> Image.Image:
    if max(image.size) <= max_side:
        return image
    smaller = image.copy()
    smaller.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return smaller


def _encode_for_detection(image: Image.Image) -> bytes:
    return _save_jpeg(_shrunk(image, DETECTION_MAX_SIDE), _DETECTION_QUALITY)


def _encode_crop(image: Image.Image) -> bytes:
    """JPEG que cabe no limite de upload da SerpApi: baixa a qualidade e, se preciso, o tamanho."""
    working = _shrunk(image, CROP_MAX_SIDE)
    while True:
        for quality in _CROP_QUALITIES:
            data = _save_jpeg(working, quality)
            if len(data) <= CROP_MAX_BYTES:
                return data
        side = int(max(working.size) * 0.8)
        if side < _MIN_RETRY_SIDE:
            return data
        working = _shrunk(working, side)


def _pixel_box(box: BoundingBox, width: int, height: int) -> tuple[int, int, int, int] | None:
    values = (box.left, box.top, box.right, box.bottom)
    if any(value < -_BOX_TOLERANCE or value > 1 + _BOX_TOLERANCE for value in values):
        return None
    left, top, right, bottom = (min(max(value, 0.0), 1.0) for value in values)
    if left >= right or top >= bottom:
        return None
    pad_x = (right - left) * CROP_PADDING
    pad_y = (bottom - top) * CROP_PADDING
    pixels = (
        int(max(left - pad_x, 0.0) * width),
        int(max(top - pad_y, 0.0) * height),
        int(min(right + pad_x, 1.0) * width),
        int(min(bottom + pad_y, 1.0) * height),
    )
    if pixels[2] - pixels[0] < CROP_MIN_SIDE or pixels[3] - pixels[1] < CROP_MIN_SIDE:
        return None
    return pixels


def _crop_garments(image: Image.Image, detections: list[GarmentDetection]) -> list[Garment]:
    garments: list[Garment] = []
    for detection in detections:
        pixels = _pixel_box(detection.box, *image.size)
        if pixels is None:
            continue
        garments.append(Garment(detection.category, detection.description, _encode_crop(image.crop(pixels))))
        if len(garments) == MAX_PIECES:
            break
    return garments


class GarmentService:
    @staticmethod
    async def detect_garments(photo: bytes) -> list[Garment]:
        """Descobre as peças de roupa da foto e devolve um recorte de cada uma.

        Só os recortes seguem para a pesquisa visual: o resto da foto (rosto incluído) não sai
        da máquina nesse passo. Levanta PhotoError, NoGarmentsError ou os erros do modelo de visão.
        """
        image = await asyncio.to_thread(_open_photo, photo)
        detections = await GarmentDetectionGateway.detect(await asyncio.to_thread(_encode_for_detection, image), MAX_PIECES)
        if not detections:
            raise NoGarmentsError()
        garments = await asyncio.to_thread(_crop_garments, image, detections)
        if not garments:
            raise NoGarmentsError("o modelo devolveu caixas inválidas ou demasiado pequenas")
        return garments
