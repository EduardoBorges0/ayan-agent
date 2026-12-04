import pytest
from fastapi.testclient import TestClient

from app_router import app

PROTECTED = sorted(
    (method.upper(), path.replace("{approval_id}", "abc").replace("{memory_id}", "1").replace("{conversation_id}", "1"))
    for path, operations in app.openapi()["paths"].items()
    if path not in {"/api/v1/health", "/api/v1/documents/download/{ticket}"}
    for method in operations
)


def test_protected_route_list_covers_the_contract():
    assert len(PROTECTED) == 32
    assert all(path.startswith("/api/v1/") for _, path in PROTECTED)


@pytest.mark.parametrize(("method", "path"), PROTECTED)
@pytest.mark.parametrize("authorization", [None, "Bearer errado", "Basic dGVzdGU6dGVzdGU=", "Bearer "])
def test_protected_routes_reject_missing_or_wrong_token(client, method, path, authorization):
    del client.headers["Authorization"]
    headers = {"Authorization": authorization} if authorization else {}

    response = client.request(method, path, headers=headers, json={})

    assert response.status_code == 401
    assert response.json() == {"error": {"code": "unauthorized", "message": "Token de acesso inválido ou em falta."}}


def test_health_is_public(client):
    del client.headers["Authorization"]

    assert client.get("/api/v1/health").status_code == 200


@pytest.mark.parametrize("token", ["", "curto-demais"])
def test_server_refuses_to_start_without_a_long_token(isolated, monkeypatch, token):
    monkeypatch.setattr("app_router.AYAN_API_TOKEN", token)

    with pytest.raises(RuntimeError, match="AYAN_API_TOKEN"):
        with TestClient(app):
            pass
