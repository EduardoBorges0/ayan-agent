import logging

from mcp_servers.outfit_mcp.server import mcp

# A SerpApi recebe a chave API no URL de cada pedido e o httpx regista cada URL ao nível INFO,
# o que a deixaria escrita no ficheiro de log do servidor.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

mcp.run("stdio")
