import time
from unittest.mock import AsyncMock

import pytest

from data.gateway.openai_gateway import OpenAIGateway
from data.model.agent_model import ModelTurn
from data.model.mcp_model import McpConnection


@pytest.fixture
def chatted(client, configured, monkeypatch, tmp_path):
    monkeypatch.setattr(
        "service.agent.agent_session_service.McpToolsService.connect",
        AsyncMock(return_value={"data": McpConnection()}),
    )
    monkeypatch.setattr(OpenAIGateway, "generate_turn", AsyncMock(return_value=ModelTurn("Olá!")))
    client.post("/api/v1/session", json={"workspace": str(tmp_path)})
    client.post("/api/v1/session/messages", json={"text": "Olá"})
    # Espera pelo fim do turno (não por um número de eventos, que muda quando se acrescentam eventos).
    while not any(
        event["event"] == "turn_finished"
        for event in client.get("/api/v1/events", params={"cursor": 0, "timeout": 5}).json()["events"]
    ):
        pass
    return client


def events_after(client, cursor, timeout=0):
    response = client.get("/api/v1/events", params={"cursor": cursor, "timeout": timeout})
    assert response.status_code == 200
    return response.json()


def test_empty_buffer_returns_at_once_with_cursor_zero(client):
    assert events_after(client, 0) == {"events": [], "next_cursor": 0}


def test_long_poll_waits_for_timeout_when_nothing_is_new(client):
    started = time.monotonic()

    page = events_after(client, 0, timeout=0.3)

    assert page == {"events": [], "next_cursor": 0}
    assert time.monotonic() - started >= 0.3


def test_events_carry_seq_version_and_data(chatted):
    page = events_after(chatted, 0)

    assert [(event["seq"], event["event"]) for event in page["events"]] == [
        (1, "session_state_changed"), (2, "user_message"), (3, "turn_started"), (4, "agent_phase"),
        (5, "assistant_message"), (6, "conversation_updated"), (7, "turn_finished"),
    ]
    assert all(event["version"] == 1 for event in page["events"])
    assert page["events"][3]["phase"] == "thinking"
    assert page["events"][4]["text"] == "Olá!"
    assert page["next_cursor"] == 7


def test_cursor_returns_only_newer_events_and_readers_do_not_consume_them(chatted):
    assert [event["seq"] for event in events_after(chatted, 3)["events"]] == [4, 5, 6, 7]
    assert events_after(chatted, 0) == events_after(chatted, 0)
    assert events_after(chatted, 7) == {"events": [], "next_cursor": 7}


def test_cursor_ahead_of_server_starts_over(chatted):
    assert events_after(chatted, 999) == events_after(chatted, 0)


@pytest.mark.parametrize("params", [{"timeout": 26}, {"timeout": -1}, {"cursor": -1}, {"cursor": "x"}])
def test_rejects_out_of_range_poll_parameters(client, params):
    response = client.get("/api/v1/events", params=params)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_input"
