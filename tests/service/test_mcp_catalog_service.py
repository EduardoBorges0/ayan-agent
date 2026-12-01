import sys
from unittest.mock import patch

from service.mcp_catalog_service import PROJECT_ROOT, builtin_server_configs


@patch("service.mcp_catalog_service.settings_gateway")
def test_tmdb_is_not_started_without_an_api_key(mock_settings):
    mock_settings.get_serpapi_api_key.return_value = None
    mock_settings.get_tmdb_api_key.return_value = None
    mock_settings.get_lastfm_api_key.return_value = None

    assert builtin_server_configs() == []


@patch("service.mcp_catalog_service.settings_gateway")
def test_tmdb_runs_bundled_server_with_key_in_its_environment(mock_settings):
    mock_settings.get_serpapi_api_key.return_value = None
    mock_settings.get_tmdb_api_key.return_value = "chave-tmdb"
    mock_settings.get_lastfm_api_key.return_value = None

    [server] = builtin_server_configs()

    assert server.name == "tmdb"
    assert server.command == sys.executable
    assert server.args == ["-m", "mcp_servers.tmdb_mcp"]
    assert server.cwd == str(PROJECT_ROOT)
    assert server.env == {"TMDB_API_KEY": "chave-tmdb"}
    assert server.trusted is True
    assert (PROJECT_ROOT / "mcp_servers" / "tmdb_mcp" / "__main__.py").exists()


@patch("service.mcp_catalog_service.settings_gateway")
def test_lastfm_is_not_started_without_an_api_key(mock_settings):
    mock_settings.get_serpapi_api_key.return_value = None
    mock_settings.get_tmdb_api_key.return_value = None
    mock_settings.get_lastfm_api_key.return_value = None

    assert builtin_server_configs() == []


@patch("service.mcp_catalog_service.settings_gateway")
def test_lastfm_runs_bundled_server_with_key_in_its_environment(mock_settings):
    mock_settings.get_serpapi_api_key.return_value = None
    mock_settings.get_tmdb_api_key.return_value = None
    mock_settings.get_lastfm_api_key.return_value = "chave-lastfm"

    [server] = builtin_server_configs()

    assert server.name == "lastfm"
    assert server.command == sys.executable
    assert server.args == ["-m", "mcp_servers.lastfm_mcp"]
    assert server.cwd == str(PROJECT_ROOT)
    assert server.env == {"LASTFM_API_KEY": "chave-lastfm"}
    assert server.trusted is True
    assert (PROJECT_ROOT / "mcp_servers" / "lastfm_mcp" / "__main__.py").exists()


@patch("service.mcp_catalog_service.settings_gateway")
def test_tmdb_and_lastfm_can_run_together(mock_settings):
    mock_settings.get_serpapi_api_key.return_value = None
    mock_settings.get_tmdb_api_key.return_value = "chave-tmdb"
    mock_settings.get_lastfm_api_key.return_value = "chave-lastfm"

    assert [server.name for server in builtin_server_configs()] == ["tmdb", "lastfm"]


def _outfit_settings(mock_settings, serpapi="chave-serpapi", openai="chave-openai", model="modelo-x"):
    mock_settings.get_tmdb_api_key.return_value = None
    mock_settings.get_lastfm_api_key.return_value = None
    mock_settings.get_serpapi_api_key.return_value = serpapi
    mock_settings.get_api_key.return_value = openai
    mock_settings.get_openai_model.return_value = model


@patch("service.mcp_catalog_service.settings_gateway")
def test_outfit_runs_bundled_server_with_its_keys_and_asks_for_approval(mock_settings):
    _outfit_settings(mock_settings)

    [server] = builtin_server_configs()

    assert server.name == "outfit"
    assert server.command == sys.executable
    assert server.args == ["-m", "mcp_servers.outfit_mcp"]
    assert server.cwd == str(PROJECT_ROOT)
    assert server.env == {"SERPAPI_API_KEY": "chave-serpapi", "OPENAI_API_KEY": "chave-openai", "OPENAI_MODEL": "modelo-x"}
    assert server.trusted is False
    assert server.show_output is True
    assert (PROJECT_ROOT / "mcp_servers" / "outfit_mcp" / "__main__.py").exists()


@patch("service.mcp_catalog_service.settings_gateway")
def test_outfit_needs_the_serpapi_key_the_openai_key_and_a_model(mock_settings):
    for missing in [{"serpapi": None}, {"openai": None}, {"model": None}]:
        _outfit_settings(mock_settings, **missing)

        assert builtin_server_configs() == []
