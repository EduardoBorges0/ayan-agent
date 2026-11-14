import asyncio

from mcp_servers.outfit_mcp.data.gateway.photo_gateway import PhotoGateway
from mcp_servers.outfit_mcp.data.gateway.serpapi.garment_image_gateway import GarmentImageGateway
from mcp_servers.outfit_mcp.data.gateway.serpapi.product_match_gateway import ProductMatchGateway
from mcp_servers.outfit_mcp.data.model.outfit_errors import ProviderRejectedError, ProviderUnavailableError
from mcp_servers.outfit_mcp.data.model.outfit_model import Garment, OutfitPiece, OutfitSearch, ProductMatch
from mcp_servers.outfit_mcp.load_env import DEFAULT_MATCHES_PER_PIECE, SEARCH_CONCURRENCY, TIME_BUDGET_SECONDS
from mcp_servers.outfit_mcp.service.garment_service import GarmentService
from mcp_servers.outfit_mcp.service.outfit_input import normalize_language, normalize_max_matches
from mcp_servers.outfit_mcp.service.outfit_operation import outfit_operation


def _describe_failure(exc: ProviderRejectedError | ProviderUnavailableError) -> str:
    if isinstance(exc, ProviderUnavailableError):
        return f"não foi possível contactar a SerpApi ({exc.reason})"
    if exc.kind == "rate_limited":
        return "a SerpApi limitou os pedidos ou a conta ficou sem pesquisas"
    return exc.message or "a SerpApi recusou o pedido"


async def _search_piece(
    garment: Garment, gate: asyncio.Semaphore, language: str | None, limit: int
) -> list[ProductMatch]:
    async with gate:
        image_id = await GarmentImageGateway.upload(garment.image)
        return await ProductMatchGateway.search_by_image(image_id, language, limit)


async def _search_all(garments: list[Garment], language: str | None, limit: int, timeout: float) -> list[object]:
    """Pesquisa todas as peças em paralelo (com limite). As que não acabam dentro do tempo
    ficam com um erro de indisponibilidade, em vez de fazerem falhar as outras."""
    gate = asyncio.Semaphore(SEARCH_CONCURRENCY)
    tasks = [asyncio.create_task(_search_piece(garment, gate, language, limit)) for garment in garments]
    try:
        _, pending = await asyncio.wait(tasks, timeout=max(timeout, 0))
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    outcomes: list[object] = []
    for task in tasks:
        if task in pending:
            outcomes.append(ProviderUnavailableError("serpapi", "tempo esgotado"))
        elif task.cancelled():
            outcomes.append(asyncio.CancelledError())
        else:
            outcomes.append(task.exception() or task.result())
    return outcomes


def _collect(garments: list[Garment], outcomes: list[object]) -> OutfitSearch:
    """Junta os resultados por peça. Uma peça que falha fica com `error` e as outras seguem;
    uma chave rejeitada, ou todas as peças a falhar, falha o pedido inteiro."""
    pieces: list[OutfitPiece] = []
    failures: list[Exception] = []
    for garment, outcome in zip(garments, outcomes):
        if isinstance(outcome, ProviderRejectedError) and outcome.kind == "invalid_api_key":
            raise outcome
        if isinstance(outcome, (ProviderRejectedError, ProviderUnavailableError)):
            failures.append(outcome)
            pieces.append(OutfitPiece(garment.category, garment.description, error=_describe_failure(outcome)))
        elif isinstance(outcome, BaseException):
            raise outcome
        else:
            pieces.append(OutfitPiece(garment.category, garment.description, matches=outcome))
    if failures and len(failures) == len(garments):
        raise failures[0]
    return OutfitSearch(pieces)


class OutfitSearchService:
    @staticmethod
    @outfit_operation
    async def search_pieces(
        photo_path: str, max_matches: int = DEFAULT_MATCHES_PER_PIECE, language: str | None = None
    ) -> OutfitSearch:
        limit = normalize_max_matches(max_matches)
        hl = normalize_language(language)

        started = asyncio.get_running_loop().time()
        photo = await PhotoGateway.read(photo_path)
        try:
            garments = await asyncio.wait_for(GarmentService.detect_garments(photo), TIME_BUDGET_SECONDS)
        except TimeoutError:
            raise ProviderUnavailableError("openai", "tempo esgotado a analisar a foto") from None

        remaining = TIME_BUDGET_SECONDS - (asyncio.get_running_loop().time() - started)
        return _collect(garments, await _search_all(garments, hl, limit, remaining))
