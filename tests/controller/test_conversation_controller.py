from unittest.mock import AsyncMock

import pytest

from data.gateway.openai_gateway import OpenAIGateway
from data.model.agent_model import ModelTurn
from data.model.mcp_model import McpConnection


@pytest.fixture
def chat(client, configured, monkeypatch, tmp_path):
    monkeypatch.setattr(
        "service.agent.agent_session_service.McpToolsService.connect",
        AsyncMock(return_value={"data": McpConnection()}),
    )
    monkeypatch.setattr(OpenAIGateway, "generate_turn", AsyncMock(return_value=ModelTurn("Que tal Chinatown?")))
    client.post("/api/v1/session", json={"workspace": str(tmp_path)})
    return client


def events(client, cursor=0):
    return client.get("/api/v1/events", params={"cursor": cursor, "timeout": 5}).json()


def say(client, text):
    cursor = events(client)["next_cursor"]
    assert client.post("/api/v1/session/messages", json={"text": text}).status_code == 202
    seen = []
    while not any(event["event"] == "turn_finished" for event in seen):
        page = events(client, cursor)
        seen += page["events"]
        cursor = page["next_cursor"]
    return seen


def test_each_turn_is_saved_and_listed(chat):
    seen = say(chat, "Um filme noir para hoje?")

    saved = next(event for event in seen if event["event"] == "conversation_updated")
    listed = chat.get("/api/v1/conversations").json()
    assert listed["total"] == 1
    assert listed["conversations"][0] | {"created_at": None, "updated_at": None} == {
        "id": saved["id"], "title": "Um filme noir para hoje?", "message_count": 2,
        "created_at": None, "updated_at": None,
    }


def test_opening_a_conversation_sends_its_messages_to_the_app(chat):
    say(chat, "Um filme noir?")
    first_id = chat.get("/api/v1/conversations").json()["conversations"][0]["id"]
    chat.post("/api/v1/session/conversation")
    say(chat, "E uma música?")

    assert chat.post(f"/api/v1/conversations/{first_id}/open").status_code == 204

    loaded = [event for event in events(chat)["events"] if event["event"] == "conversation_loaded"][-1]
    assert loaded["id"] == first_id
    assert loaded["messages"] == [
        {"role": "user", "text": "Um filme noir?", "attachments": []},
        {"role": "assistant", "text": "Que tal Chinatown?"},
    ]
    # O modelo continua a conversa aberta, com o histórico dela.
    say(chat, "E outro?")
    history = OpenAIGateway.generate_turn.await_args.args[0]
    assert [message.content for message in history] == ["Um filme noir?", "Que tal Chinatown?", "E outro?"]


def test_restarting_the_backend_restores_the_last_conversation(chat, open_client, tmp_path):
    say(chat, "Lembra-te disto?")

    with open_client() as restarted:  # novo processo: estado em memória perdido, base de dados igual
        restarted.post("/api/v1/session", json={"workspace": str(tmp_path)})
        loaded = [event for event in events(restarted)["events"] if event["event"] == "conversation_loaded"]

    assert loaded and loaded[-1]["messages"][0]["text"] == "Lembra-te disto?"


def test_deleting_the_open_conversation_starts_a_new_one(chat):
    say(chat, "Apaga isto depois.")
    conversation_id = chat.get("/api/v1/conversations").json()["conversations"][0]["id"]
    cursor = events(chat)["next_cursor"]

    assert chat.delete(f"/api/v1/conversations/{conversation_id}").status_code == 204

    assert [event["event"] for event in events(chat, cursor)["events"]] == ["conversation_reset"]
    assert chat.get("/api/v1/conversations").json()["total"] == 0


@pytest.mark.parametrize("method", ["post", "delete"])
def test_unknown_conversation_is_404(chat, method):
    path = "/api/v1/conversations/999" + ("/open" if method == "post" else "")

    response = getattr(chat, method)(path)

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "conversation_not_found"


def test_list_is_paginated(chat):
    response = chat.get("/api/v1/conversations", params={"limit": 101})

    assert response.status_code == 422


def test_learned_memories_reach_the_app_after_the_conversation_goes_quiet(chat, monkeypatch):
    monkeypatch.setattr("service.session_service.LEARN_AFTER_IDLE_SECONDS", 0)
    monkeypatch.setattr("service.memory_service._compact_if_needed", AsyncMock())

    async def reply(messages, instructions, *args, **kwargs):
        if "extrais factos" in instructions:  # o pedido da memória automática
            return ModelTurn("- Gosta de filmes noir.")
        return ModelTurn("Anotado!")

    monkeypatch.setattr(OpenAIGateway, "generate_turn", AsyncMock(side_effect=reply))
    cursor = events(chat)["next_cursor"]
    chat.post("/api/v1/session/messages", json={"text": "Adoro filmes noir."})

    learned = []
    while not learned:
        page = events(chat, cursor)
        cursor = page["next_cursor"]
        learned = [event for event in page["events"] if event["event"] == "memories_learned"]

    assert learned[0]["memories"] == ["Gosta de filmes noir."]
    assert [m["content"] for m in chat.get("/api/v1/memories").json()["memories"]] == ["Gosta de filmes noir."]
