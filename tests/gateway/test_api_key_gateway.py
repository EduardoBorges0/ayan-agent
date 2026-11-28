import httpx
import pytest

from data.gateway.api_key_gateway import ApiKeyGateway, ProviderUnavailableError


@pytest.fixture
def mock_provider(monkeypatch):
    def install(handler):
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            "data.gateway.api_key_gateway.new_validation_client", lambda: httpx.AsyncClient(transport=transport)
        )

    return install


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["key-for-test", "eyJ.test.signature"])
async def test_tmdb_accepts_api_key_and_read_access_token(mock_provider, key):
    def respond(request):
        assert request.url.path == "/3/authentication"
        if key.startswith("eyJ"):
            assert request.headers["Authorization"] == f"Bearer {key}"
            assert "api_key" not in request.url.params
        else:
            assert request.url.params["api_key"] == key
            assert "Authorization" not in request.headers
        return httpx.Response(200, json={"success": True})

    mock_provider(respond)
    assert await ApiKeyGateway.validate_tmdb(key)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [10, "26"])
async def test_lastfm_identifies_rejected_keys_in_json(mock_provider, error):
    def respond(request):
        assert request.url.params["method"] == "artist.search"
        assert request.url.params["limit"] == "1"
        return httpx.Response(200, json={"error": error})

    mock_provider(respond)
    assert not await ApiKeyGateway.validate_lastfm("key-for-test")


@pytest.mark.asyncio
async def test_serpapi_uses_account_endpoint_and_handles_rejection(mock_provider):
    def respond(request):
        assert request.url.path == "/account.json"
        return httpx.Response(403, text="Forbidden")

    mock_provider(respond)
    assert not await ApiKeyGateway.validate_serpapi("key-for-test")


@pytest.mark.asyncio
@pytest.mark.parametrize("validate", [
    ApiKeyGateway.validate_tmdb, ApiKeyGateway.validate_lastfm, ApiKeyGateway.validate_serpapi,
])
async def test_provider_failures_do_not_disclose_response_or_key(mock_provider, validate):
    mock_provider(lambda request: httpx.Response(503, json={"error": "key-for-test"}))
    with pytest.raises(ProviderUnavailableError, match="503") as error:
        await validate("key-for-test")
    assert "key-for-test" not in str(error.value)
