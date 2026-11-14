from mcp_servers.outfit_mcp.config.connections.serpapi_connection import PROVIDER, SerpApiConnect
from mcp_servers.outfit_mcp.data.model.outfit_errors import ProviderUnavailableError
from mcp_servers.outfit_mcp.load_env import SERPAPI_IMAGE_URL


class GarmentImageGateway:
    @staticmethod
    async def upload(image_jpeg: bytes) -> str:
        """Envia o recorte de uma peça para a SerpApi (API de imagens) e devolve o `image_id`.

        O id expira passados 10 minutos e só serve para a pesquisa seguinte. O recorte não fica
        num URL público: só a SerpApi o recebe.
        """
        payload = await SerpApiConnect.request("POST", SERPAPI_IMAGE_URL, files={"image": ("peca.jpg", image_jpeg, "image/jpeg")})
        image_id = payload.get("image_id") if payload else None
        if not isinstance(image_id, str) or not image_id:
            raise ProviderUnavailableError(PROVIDER, "a SerpApi não devolveu o identificador da imagem")
        return image_id
