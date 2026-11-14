from dataclasses import dataclass, field


@dataclass(frozen=True)
class BoundingBox:
    """Caixa normalizada: cada valor é uma fração (0 a 1) da largura/altura da foto."""

    left: float
    top: float
    right: float
    bottom: float


@dataclass(frozen=True)
class GarmentDetection:
    category: str
    description: str
    box: BoundingBox


@dataclass(frozen=True)
class Garment:
    """Uma peça já recortada, pronta a enviar para a pesquisa visual."""

    category: str
    description: str
    image: bytes


@dataclass(frozen=True)
class ProductMatch:
    title: str
    link: str | None = None
    source: str | None = None


@dataclass(frozen=True)
class OutfitPiece:
    category: str
    description: str
    matches: list[ProductMatch] = field(default_factory=list)
    error: str | None = None


@dataclass(frozen=True)
class OutfitSearch:
    pieces: list[OutfitPiece]
