from mcp_servers.outfit_mcp.config.connections.serpapi_connection import SerpApiConnect
from mcp_servers.outfit_mcp.data.model.outfit_model import ProductMatch
from mcp_servers.outfit_mcp.load_env import SERPAPI_SEARCH_URL

MAX_TITLE_CHARS = 200


def _text(value: object, limit: int = MAX_TITLE_CHARS) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()[:limit]


def _url(value: object) -> str | None:
    text = _text(value, 2000)
    return text if text and text.lower().startswith(("http://", "https://")) else None


def _map_match(item: object) -> ProductMatch | None:
    if not isinstance(item, dict):
        return None
    title = _text(item.get("title"))
    if title is None:
        return None
    return ProductMatch(title=title, link=_url(item.get("link")), source=_text(item.get("source"), 80))


class ProductMatchGateway:
    @staticmethod
    async def search_by_image(image_id: str, language: str | None, limit: int) -> list[ProductMatch]:
        """Pesquisa no Google Lens (via SerpApi) uma imagem já enviada. Devolve as correspondências
        visuais, pela ordem do Google, ou uma lista vazia se não houver resultados.

        O tipo 'products' do Lens foi descontinuado pela Google.
        """
        params: dict[str, str | int] = {"engine": "google_lens", "type": "visual_matches", "image_id": image_id}
        if language:
            params["hl"] = language
        payload = await SerpApiConnect.request("GET", SERPAPI_SEARCH_URL, params=params)
        items = payload.get("visual_matches") if payload else None
        matches = [match for match in (_map_match(item) for item in items or []) if match is not None]
        return matches[:limit]
