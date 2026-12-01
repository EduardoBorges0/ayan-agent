import sys
from pathlib import Path

from data.gateway import mcp_config_gateway, settings_gateway
from data.model.mcp_model import McpServerConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_server_configs() -> tuple[list[McpServerConfig], list[str]]:
    return mcp_config_gateway.load_server_configs()


def add_server(server: McpServerConfig) -> None:
    mcp_config_gateway.add_server(server)


def remove_server(name: str) -> bool:
    return mcp_config_gateway.remove_server(name)


def builtin_server_configs() -> list[McpServerConfig]:
    servers = []
    tmdb_api_key = settings_gateway.get_tmdb_api_key()
    if tmdb_api_key:
        servers.append(McpServerConfig(
            name="tmdb",
            command=sys.executable,
            args=["-m", "mcp_servers.tmdb_mcp"],
            cwd=str(PROJECT_ROOT),
            env={"TMDB_API_KEY": tmdb_api_key},
            trusted=True,
        ))
    lastfm_api_key = settings_gateway.get_lastfm_api_key()
    if lastfm_api_key:
        servers.append(McpServerConfig(
            name="lastfm",
            command=sys.executable,
            args=["-m", "mcp_servers.lastfm_mcp"],
            cwd=str(PROJECT_ROOT),
            env={"LASTFM_API_KEY": lastfm_api_key},
            trusted=True,
        ))
    serpapi_api_key = settings_gateway.get_serpapi_api_key()
    openai_api_key = settings_gateway.get_api_key()
    # A pesquisa de looks usa visão da OpenAI, mesmo quando a conversa corre num modelo local.
    openai_model = settings_gateway.get_openai_model()
    if serpapi_api_key and openai_api_key and openai_model:
        # Não é "trusted": recebe um caminho de ficheiro e envia imagens para a OpenAI e a SerpApi,
        # por isso o agente pede aprovação (mostrando o caminho) antes da primeira utilização.
        servers.append(McpServerConfig(
            name="outfit",
            command=sys.executable,
            args=["-m", "mcp_servers.outfit_mcp"],
            cwd=str(PROJECT_ROOT),
            env={"SERPAPI_API_KEY": serpapi_api_key, "OPENAI_API_KEY": openai_api_key, "OPENAI_MODEL": openai_model},
            trusted=False,
            show_output=True,
        ))
    return servers
