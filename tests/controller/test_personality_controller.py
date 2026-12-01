import pytest

from service.personality_service import DEFAULT_PERSONALITY, MAX_PERSONALITY_LENGTH


def test_first_read_returns_default_personality(client):
    response = client.get("/api/v1/personality")

    assert response.status_code == 200
    assert response.json() == {"text": DEFAULT_PERSONALITY}


def test_update_saves_trimmed_text_and_read_returns_it(client):
    response = client.put("/api/v1/personality", json={"text": "  Fazes piadas.\n"})

    assert response.status_code == 200
    assert response.json() == {"text": "Fazes piadas."}
    assert client.get("/api/v1/personality").json() == {"text": "Fazes piadas."}


@pytest.mark.parametrize(("body", "code"), [
    ({"text": "   "}, "empty_personality"),
    ({"text": "x" * (MAX_PERSONALITY_LENGTH + 1)}, "personality_too_long"),
    ({"text": 3}, "invalid_input"),
])
def test_update_rejects_invalid_text(client, body, code):
    response = client.put("/api/v1/personality", json=body)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == code
    assert client.get("/api/v1/personality").json() == {"text": DEFAULT_PERSONALITY}
