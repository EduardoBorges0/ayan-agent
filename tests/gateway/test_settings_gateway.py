from unittest.mock import patch

from keyring.errors import PasswordDeleteError

from data.gateway import settings_gateway


@patch("data.gateway.settings_gateway.keyring")
@patch("data.gateway.settings_gateway.OPENAI_API_KEY", "chave-do-ambiente")
def test_env_api_key_takes_priority_over_stored_key(mock_keyring):
    mock_keyring.get_password.return_value = "chave-guardada"

    assert settings_gateway.get_api_key() == "chave-do-ambiente"


@patch("data.gateway.settings_gateway.keyring")
@patch("data.gateway.settings_gateway.OPENAI_API_KEY", None)
def test_stored_key_is_read_from_keyring_when_env_is_empty(mock_keyring):
    mock_keyring.get_password.return_value = "chave-guardada"

    assert settings_gateway.get_api_key() == "chave-guardada"
    mock_keyring.get_password.assert_called_once_with("ayan", "openai_api_key")


@patch("data.gateway.settings_gateway.keyring")
def test_delete_api_key_returns_false_when_nothing_is_stored(mock_keyring):
    mock_keyring.delete_password.side_effect = PasswordDeleteError()

    assert settings_gateway.delete_api_key() is False


@patch("data.gateway.settings_gateway.OPENAI_MODEL", None)
def test_saved_model_is_read_back_from_user_config_dir(tmp_path):
    with patch("data.gateway.settings_gateway.USER_CONFIG_DIR", tmp_path / "ayan"):
        assert settings_gateway.get_model() is None

        settings_gateway.save_model("modelo-de-teste")

        assert settings_gateway.get_model() == "modelo-de-teste"


@patch("data.gateway.settings_gateway.keyring")
@patch("data.gateway.settings_gateway.LASTFM_API_KEY", "chave-do-ambiente")
def test_lastfm_env_key_takes_priority_over_stored_key(mock_keyring):
    mock_keyring.get_password.return_value = "chave-guardada"

    assert settings_gateway.get_lastfm_api_key() == "chave-do-ambiente"


@patch("data.gateway.settings_gateway.keyring")
@patch("data.gateway.settings_gateway.LASTFM_API_KEY", None)
def test_lastfm_key_is_stored_in_and_read_from_keyring(mock_keyring):
    mock_keyring.get_password.return_value = "chave-guardada"

    settings_gateway.save_lastfm_api_key("chave-nova")

    mock_keyring.set_password.assert_called_once_with("ayan", "lastfm_api_key", "chave-nova")
    assert settings_gateway.get_lastfm_api_key() == "chave-guardada"
    mock_keyring.get_password.assert_called_once_with("ayan", "lastfm_api_key")


@patch("data.gateway.settings_gateway.keyring")
@patch("data.gateway.settings_gateway.SERPAPI_API_KEY", "chave-do-ambiente")
def test_serpapi_env_key_takes_priority_over_stored_key(mock_keyring):
    mock_keyring.get_password.return_value = "chave-guardada"

    assert settings_gateway.get_serpapi_api_key() == "chave-do-ambiente"


@patch("data.gateway.settings_gateway.keyring")
@patch("data.gateway.settings_gateway.SERPAPI_API_KEY", None)
def test_serpapi_key_is_stored_in_and_read_from_keyring(mock_keyring):
    mock_keyring.get_password.return_value = "chave-guardada"

    settings_gateway.save_serpapi_api_key("chave-nova")

    mock_keyring.set_password.assert_called_once_with("ayan", "serpapi_api_key", "chave-nova")
    assert settings_gateway.get_serpapi_api_key() == "chave-guardada"
    mock_keyring.get_password.assert_called_once_with("ayan", "serpapi_api_key")
