from unittest.mock import AsyncMock, patch

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_servers.outfit_mcp.data.model.outfit_model import OutfitPiece, OutfitSearch, ProductMatch
from mcp_servers.outfit_mcp.server import _format_search, _unwrap, mcp

SERVICE = "mcp_servers.outfit_mcp.server.OutfitSearchService"


@pytest.mark.asyncio
async def test_only_the_outfit_search_tool_is_registered_and_it_is_read_only():
    tools = await mcp.list_tools()

    assert {tool.name for tool in tools} == {"search_outfit_pieces"}
    assert all(tool.annotations.read_only_hint for tool in tools)
    assert all(len(f"outfit__{tool.name}") <= 64 for tool in tools)


@pytest.mark.asyncio
@patch(SERVICE)
async def test_tool_returns_the_formatted_text(mock_service):
    search = OutfitSearch(pieces=[OutfitPiece("camiseta", "branca", matches=[ProductMatch("Camiseta", "https://loja.example/c", "Loja")])])
    mock_service.search_pieces = AsyncMock(return_value={"success": True, "data": search})

    result = await mcp.call_tool("search_outfit_pieces", {"photo_path": "C:\\fotos\\look.jpg"})

    assert not result.is_error
    assert result.content[0].text == "[camiseta] branca\n\nNome: Camiseta\nSite: Loja\nLink: https://loja.example/c"
    assert result.structured_content["pieces"][0]["matches"][0]["title"] == "Camiseta"
    mock_service.search_pieces.assert_awaited_once_with("C:\\fotos\\look.jpg", 5, None)


def test_each_product_has_name_site_and_link_separated_by_a_blank_line():
    search = OutfitSearch(pieces=[OutfitPiece("calçado", "tênis branco", matches=[
        ProductMatch("Tênis A", "https://a.example/t", "Loja A"),
        ProductMatch("Tênis B", "https://b.example/t", "Loja B"),
    ])])

    assert _format_search(search) == (
        "[calçado] tênis branco\n\n"
        "Nome: Tênis A\nSite: Loja A\nLink: https://a.example/t\n\n"
        "Nome: Tênis B\nSite: Loja B\nLink: https://b.example/t"
    )


def test_missing_site_or_link_keeps_the_three_lines():
    text = _format_search(OutfitSearch(pieces=[OutfitPiece("bolsa", "preta", matches=[ProductMatch("Bolsa")])]))

    assert text.endswith("Nome: Bolsa\nSite: não informado\nLink: não disponível")


def test_pieces_are_separated_and_failed_or_empty_ones_say_so():
    search = OutfitSearch(pieces=[
        OutfitPiece("camiseta", "branca", matches=[ProductMatch("Camiseta", "https://x.example", "Loja")]),
        OutfitPiece("calças", "jeans", error="a SerpApi limitou os pedidos"),
        OutfitPiece("chapéu", "boné"),
    ])

    blocks = _format_search(search).split("\n\n\n")

    assert len(blocks) == 3
    assert blocks[1] == "[calças] jeans\n\nErro: a SerpApi limitou os pedidos"
    assert blocks[2] == "[chapéu] boné\n\nSem resultados."


@pytest.mark.asyncio
@patch(SERVICE)
async def test_service_error_becomes_tool_error_with_reason(mock_service):
    mock_service.search_pieces = AsyncMock(
        return_value={"success": False, "error": "invalid_photo", "detail": "A foto não existe nesse caminho."}
    )

    with pytest.raises(ToolError) as raised:
        await mcp.call_tool("search_outfit_pieces", {"photo_path": "C:\\x.jpg"})

    assert "Não consegui usar a foto" in str(raised.value)
    assert "A foto não existe" in str(raised.value)


@pytest.mark.asyncio
@patch(SERVICE)
@pytest.mark.parametrize("arguments", [{"photo_path": "C:\\x.jpg", "max_matches": 0}, {"photo_path": "C:\\x.jpg", "max_matches": 11}, {}])
async def test_invalid_arguments_are_rejected_before_reaching_service(mock_service, arguments):
    mock_service.search_pieces = AsyncMock()

    with pytest.raises(ToolError):
        await mcp.call_tool("search_outfit_pieces", arguments)

    mock_service.search_pieces.assert_not_called()


def test_every_error_code_the_service_can_return_has_a_message():
    for code in ["invalid_input", "invalid_photo", "no_garments", "openai_key_rejected", "serpapi_key_rejected",
                 "rate_limited", "vision_failed", "search_failed", "unavailable"]:
        with pytest.raises(ToolError) as raised:
            _unwrap({"success": False, "error": code})
        assert "Erro inesperado" not in str(raised.value)
