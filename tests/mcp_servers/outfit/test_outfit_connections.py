from unittest.mock import patch

import httpx
import pytest

from mcp_servers.outfit_mcp.config.connections import http_retry, openai_vision_connection, serpapi_connection
from mcp_servers.outfit_mcp.config.connections.openai_vision_connection import OpenAIVisionConnect
from mcp_servers.outfit_mcp.config.connections.serpapi_connection import SerpApiConnect
from mcp_servers.outfit_mcp.data.model.outfit_errors import ProviderRejectedError, ProviderUnavailableError

SECRET = "chave-secreta-123"
SEARCH_URL = "https://serpapi.com/search.json"
IMAGE_URL = "https://serpapi.com/image"


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _serpapi(handler):
    return (
        patch.object(serpapi_connection, "SERPAPI_API_KEY", SECRET),
        patch.object(http_retry, "HTTP_RETRY_BACKOFF_SECONDS", 0),
        patch.object(SerpApiConnect, "_client_instance", return_value=_client(handler)),
    )


async def _call_serpapi(handler, *args, **kwargs):
    first, second, third = _serpapi(handler)
    with first, second, third:
        return await SerpApiConnect.request(*args, **kwargs)


@pytest.mark.asyncio
async def test_get_sends_the_key_as_a_query_parameter():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(request.url.params)
        return httpx.Response(200, json={"visual_matches": []})

    payload = await _call_serpapi(handler, "GET", SEARCH_URL, params={"engine": "google_lens", "image_id": "abc"})

    assert payload == {"visual_matches": []}
    assert seen == {"engine": "google_lens", "image_id": "abc", "api_key": SECRET}


@pytest.mark.asyncio
async def test_upload_sends_the_key_in_the_form_body_never_in_the_url():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = request.read()
        return httpx.Response(200, json={"image_id": "img-1"})

    payload = await _call_serpapi(
        handler, "POST", IMAGE_URL, files={"image": ("peca.jpg", b"\xff\xd8bytes", "image/jpeg")}
    )

    assert payload == {"image_id": "img-1"}
    assert SECRET not in seen["url"]
    assert SECRET.encode() in seen["body"]
    assert b'name="image"' in seen["body"]


@pytest.mark.asyncio
async def test_missing_key_is_reported_as_invalid_key():
    with patch.object(serpapi_connection, "SERPAPI_API_KEY", ""):
        with pytest.raises(ProviderRejectedError) as raised:
            await SerpApiConnect.request("GET", SEARCH_URL)

    assert raised.value.kind == "invalid_api_key"


@pytest.mark.asyncio
async def test_error_messages_never_contain_the_key():
    handler = lambda request: httpx.Response(401, json={"error": f"Invalid API key. {SECRET}"})

    with pytest.raises(ProviderRejectedError) as raised:
        await _call_serpapi(handler, "GET", SEARCH_URL)

    assert raised.value.kind == "invalid_api_key"
    assert SECRET not in raised.value.message


@pytest.mark.asyncio
async def test_empty_search_is_returned_as_none():
    handler = lambda request: httpx.Response(200, json={"error": "Google hasn't returned any results for this query."})

    assert await _call_serpapi(handler, "GET", SEARCH_URL) is None


@pytest.mark.asyncio
async def test_rate_limit_is_reported_with_its_kind():
    handler = lambda request: httpx.Response(429, json={"error": "Your account has run out of searches."})

    with pytest.raises(ProviderRejectedError) as raised:
        await _call_serpapi(handler, "GET", SEARCH_URL)

    assert raised.value.kind == "rate_limited"


@pytest.mark.asyncio
async def test_other_api_errors_keep_the_message():
    handler = lambda request: httpx.Response(400, json={"error": "Invalid image format."})

    with pytest.raises(ProviderRejectedError) as raised:
        await _call_serpapi(handler, "POST", IMAGE_URL, files={"image": ("a.jpg", b"x", "image/jpeg")})

    assert raised.value.kind == "api_error"
    assert "Invalid image format" in raised.value.message


@pytest.mark.asyncio
async def test_server_errors_are_retried_then_reported_as_unavailable_without_the_url():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503, text="indisponível")

    with pytest.raises(ProviderUnavailableError) as raised:
        await _call_serpapi(handler, "GET", SEARCH_URL)

    assert len(calls) == 3
    assert "503" in raised.value.reason
    assert SECRET not in raised.value.reason and "serpapi.com" not in raised.value.reason


@pytest.mark.asyncio
async def test_network_failures_are_retried_and_reported_without_details_of_the_request():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sem rede", request=request)

    with pytest.raises(ProviderUnavailableError) as raised:
        await _call_serpapi(handler, "GET", SEARCH_URL)

    assert "ConnectError" in raised.value.reason


@pytest.mark.asyncio
async def test_non_json_response_is_unavailable():
    handler = lambda request: httpx.Response(200, text="<html>")

    with pytest.raises(ProviderUnavailableError):
        await _call_serpapi(handler, "GET", SEARCH_URL)


def _openai(handler):
    return (
        patch.object(openai_vision_connection, "OPENAI_API_KEY", SECRET),
        patch.object(openai_vision_connection, "OPENAI_MODEL", "modelo-x"),
        patch.object(http_retry, "HTTP_RETRY_BACKOFF_SECONDS", 0),
        patch.object(OpenAIVisionConnect, "_client_instance", return_value=_client(handler)),
    )


async def _call_openai(handler, payload):
    first, second, third, fourth = _openai(handler)
    with first, second, third, fourth:
        return await OpenAIVisionConnect.chat_completion(payload)


@pytest.mark.asyncio
async def test_openai_request_uses_configured_model_bearer_key_and_no_storage():
    import json

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.read())
        return httpx.Response(200, json={"choices": []})

    body = await _call_openai(handler, {"messages": []})

    assert body == {"choices": []}
    assert seen["auth"] == f"Bearer {SECRET}"
    assert seen["body"]["model"] == "modelo-x"
    assert seen["body"]["store"] is False


@pytest.mark.asyncio
async def test_openai_401_is_an_invalid_key():
    handler = lambda request: httpx.Response(401, json={"error": {"message": "Incorrect API key"}})

    with pytest.raises(ProviderRejectedError) as raised:
        await _call_openai(handler, {})

    assert (raised.value.provider, raised.value.kind) == ("openai", "invalid_api_key")


@pytest.mark.asyncio
async def test_openai_429_is_rate_limited_and_400_keeps_the_api_message():
    with pytest.raises(ProviderRejectedError) as limited:
        await _call_openai(lambda request: httpx.Response(429, json={"error": {"message": "Quota"}}), {})
    with pytest.raises(ProviderRejectedError) as rejected:
        await _call_openai(lambda request: httpx.Response(400, json={"error": {"message": "image_url não suportado"}}), {})

    assert limited.value.kind == "rate_limited"
    assert rejected.value.kind == "api_error"
    assert "image_url" in rejected.value.message


@pytest.mark.asyncio
async def test_openai_without_key_or_model_is_reported_before_any_request():
    with patch.object(openai_vision_connection, "OPENAI_API_KEY", ""):
        with pytest.raises(ProviderRejectedError) as raised:
            await OpenAIVisionConnect.chat_completion({})

    assert raised.value.kind == "invalid_api_key"
