import pytest

from data.gateway.memory_gateway import MemoryGateway


@pytest.fixture
def remembered(client):
    return [MemoryGateway.add("Prefere respostas curtas."), MemoryGateway.add("Trabalha na Almovi.")]


def test_lists_memories_with_summary(client, remembered):
    MemoryGateway.compact("Gosta de jazz.", 0)

    response = client.get("/api/v1/memories")

    assert response.status_code == 200
    assert response.json()["summary"] == "Gosta de jazz."
    assert [memory["content"] for memory in response.json()["memories"]] == [
        "Prefere respostas curtas.", "Trabalha na Almovi.",
    ]


def test_empty_memory_has_no_summary(client):
    assert client.get("/api/v1/memories").json() == {"summary": None, "memories": []}


def test_forget_returns_deleted_memory_then_404(client, remembered):
    first = remembered[0]

    response = client.delete(f"/api/v1/memories/{first.id}")

    assert response.status_code == 200
    assert response.json() == {"id": first.id, "content": first.content, "created_at": first.created_at}
    assert [memory["id"] for memory in client.get("/api/v1/memories").json()["memories"]] == [remembered[1].id]
    again = client.delete(f"/api/v1/memories/{first.id}")
    assert again.status_code == 404
    assert again.json()["error"]["code"] == "memory_not_found"


@pytest.mark.parametrize("memory_id", ["0", "abc", str(2**63)])
def test_forget_rejects_invalid_ids(client, memory_id):
    response = client.delete(f"/api/v1/memories/{memory_id}")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_input"
