import base64
import io
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from data.gateway.openai_gateway import LLMUnavailableError, OpenAIGateway
from data.model.agent_model import ModelTurn, ToolCall
from data.model.mcp_model import McpCallResult, McpConnection, McpToolInfo
from service.agent.mcp_tools import _to_agent_tool


@pytest.fixture
def mcp(monkeypatch):
    tool = _to_agent_tool(McpToolInfo("library", "search", "", {}), trusted=False, show_output=True)
    monkeypatch.setattr(
        "service.agent.agent_session_service.McpToolsService.connect",
        AsyncMock(return_value={"data": McpConnection([tool], {"library": 1}, ["aviso de teste"])}),
    )
    gateway = AsyncMock(return_value=McpCallResult(text="Resultado direto", is_error=False))
    monkeypatch.setattr("service.agent.mcp_tools.McpGateway.call_tool", gateway)
    return gateway


@pytest.fixture
def openai(monkeypatch):
    generate = AsyncMock(side_effect=[
        ModelTurn("", [ToolCall("first", "library__search", '{"query": "Jazz"}')]),
        ModelTurn("Encontrei este resultado."),
    ])
    monkeypatch.setattr(OpenAIGateway, "generate_turn", generate)
    return generate


@pytest.fixture
def started(client, configured, mcp, openai, tmp_path):
    response = client.post("/api/v1/session", json={"workspace": str(tmp_path)})
    assert response.status_code == 200
    return client


def collect_until(client, kind, cursor=0):
    events = []
    while not any(event["event"] == kind for event in events):
        response = client.get("/api/v1/events", params={"cursor": cursor, "timeout": 5})
        assert response.status_code == 200
        page = response.json()
        assert page["events"], f"Evento ausente: {kind}"
        events.extend(page["events"])
        cursor = page["next_cursor"]
    return events, cursor


def kinds(events):
    return [event["event"] for event in events]


def png_payload() -> str:
    image = io.BytesIO()
    Image.new("RGB", (2, 2), "white").save(image, "PNG")
    return base64.b64encode(image.getvalue()).decode("ascii")


def test_start_session_requires_setup_first(client, tmp_path):
    response = client.post("/api/v1/session", json={"workspace": str(tmp_path)})

    assert response.status_code == 412
    assert response.json()["error"]["code"] == "setup_required"


def test_start_session_returns_state_and_get_session_reads_it_back(started, tmp_path):
    expected = {
        "workspace": str(tmp_path.resolve()),
        "servers": {"library": 1},
        "warnings": ["aviso de teste"],
        "tools": [{"name": "library__search", "approved": False, "requires_approval": True}],
    }

    assert started.get("/api/v1/session").json() == expected
    assert started.post("/api/v1/session").json() == expected


@pytest.mark.parametrize("workspace", ["   ", "C:/pasta/que/nao/existe/ayan"])
def test_start_session_rejects_blank_or_missing_workspace(client, configured, workspace):
    response = client.post("/api/v1/session", json={"workspace": workspace})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_workspace"


def test_send_message_before_session_is_rejected_with_setup_required(client):
    response = client.post("/api/v1/session/messages", json={"text": "Olá"})

    assert response.status_code == 412
    assert response.json()["error"]["code"] == "setup_required"


@pytest.mark.parametrize("approved", [True, False])
def test_turn_requests_approval_then_finishes(started, mcp, approved):
    response = started.post("/api/v1/session/messages", json={"text": "Busque jazz"})
    assert response.status_code == 202
    assert response.json() == {"accepted": True}

    events, cursor = collect_until(started, "approval_requested")
    approval = events[-1]
    assert kinds(events) == [
        "session_state_changed", "user_message", "turn_started", "agent_phase", "tool_started", "approval_requested",
    ]
    assert [event["seq"] for event in events] == list(range(1, len(events) + 1))
    assert approval["version"] == 1 and "Jazz" in approval["arguments"]

    busy = started.post("/api/v1/session/messages", json={"text": "Outra mensagem"})
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "turn_in_progress"
    wrong = started.post("/api/v1/session/approvals/wrong", json={"approved": True})
    assert wrong.status_code == 409 and wrong.json()["error"]["code"] == "approval_expired"
    mcp.assert_not_awaited()

    answer = started.post(f"/api/v1/session/approvals/{approval['id']}", json={"approved": approved})
    assert answer.status_code == 204

    events, _ = collect_until(started, "turn_finished", cursor)
    # Depois da ferramenta o modelo volta a correr, agora a analisar os resultados.
    expected = ["approval_closed", "tool_finished", "agent_phase", "assistant_message", "conversation_updated", "turn_finished"]
    if approved:
        expected.insert(2, "display_block")
        mcp.assert_awaited_once_with("library", "search", {"query": "Jazz"})
    else:
        mcp.assert_not_awaited()
    assert kinds(events) == expected
    assert next(event for event in events if event["event"] == "agent_phase")["phase"] == "analyzing"
    assert events[1]["status"] == ("completed" if approved else "refused")
    assert events[-3]["text"] == "Encontrei este resultado."
    late = started.post(f"/api/v1/session/approvals/{approval['id']}", json={"approved": approved})
    assert late.status_code == 409


def test_failed_turn_reports_error_event(started, openai):
    openai.side_effect = LLMUnavailableError("HTTP 429: quota da conta X")

    assert started.post("/api/v1/session/messages", json={"text": "Olá"}).status_code == 202

    events, _ = collect_until(started, "turn_finished")
    assert kinds(events)[-4:] == ["turn_started", "agent_phase", "turn_failed", "turn_finished"]
    assert events[-2]["error"] == "llm_unavailable"
    assert "quota" not in str(events)


def test_cancel_stops_turn_waiting_for_approval(started, mcp):
    started.post("/api/v1/session/messages", json={"text": "Busque jazz"})
    _, cursor = collect_until(started, "approval_requested")

    assert started.post("/api/v1/session/turn/cancel").status_code == 204

    events, _ = collect_until(started, "turn_finished", cursor)
    assert kinds(events) == ["approval_closed", "turn_cancelled", "turn_finished"]
    mcp.assert_not_awaited()
    assert started.post("/api/v1/session/messages", json={"text": "De novo"}).status_code == 202


def test_unanswered_approval_times_out_as_refusal(monkeypatch, open_client, configured, mcp, openai, tmp_path):
    monkeypatch.setattr("app_router.APPROVAL_TIMEOUT_SECONDS", 1)
    with open_client() as client:
        client.post("/api/v1/session", json={"workspace": str(tmp_path)})
        client.post("/api/v1/session/messages", json={"text": "Busque jazz"})

        events, _ = collect_until(client, "turn_finished")

    assert "approval_closed" in kinds(events)
    assert next(event for event in events if event["event"] == "tool_finished")["status"] == "refused"
    mcp.assert_not_awaited()


def test_shutdown_cancels_pending_approval_and_stops_mcp_servers(
    monkeypatch, open_client, configured, mcp, openai, tmp_path
):
    disconnect = AsyncMock()
    monkeypatch.setattr("service.agent.agent_session_service.McpToolsService.disconnect", disconnect)
    with open_client() as client:
        client.post("/api/v1/session", json={"workspace": str(tmp_path)})
        client.post("/api/v1/session/messages", json={"text": "Busque jazz"})
        collect_until(client, "approval_requested")
        disconnects_while_running = disconnect.await_count

    mcp.assert_not_awaited()
    assert disconnect.await_count == disconnects_while_running + 1


def test_new_conversation_is_refused_while_turn_runs(started):
    started.post("/api/v1/session/messages", json={"text": "Busque jazz"})
    collect_until(started, "approval_requested")

    response = started.post("/api/v1/session/conversation")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "session_busy"


def test_new_conversation_returns_204_when_idle(started):
    assert started.post("/api/v1/session/conversation").status_code == 204


def test_user_message_and_conversation_reset_are_replayable_events(started):
    started.post("/api/v1/session/messages", json={"text": "  Busque jazz  "})
    started.post(f"/api/v1/session/approvals/{collect_until(started, 'approval_requested')[0][-1]['id']}",
                 json={"approved": False})
    collect_until(started, "turn_finished")
    started.post("/api/v1/session/conversation")

    events, _ = collect_until(started, "conversation_reset")
    user = next(event for event in events if event["event"] == "user_message")
    assert (user["text"], user["attachments"]) == ("Busque jazz", [])
    assert kinds(events)[-1] == "conversation_reset"


def test_changing_workspace_resets_the_conversation(started, tmp_path):
    other = tmp_path / "outra"
    other.mkdir()

    assert started.post("/api/v1/session", json={"workspace": str(other)}).status_code == 200

    events, _ = collect_until(started, "conversation_reset")
    assert kinds(events)[-2:] == ["conversation_reset", "session_state_changed"]


@pytest.mark.parametrize(("body", "code"), [
    ({"text": "x" * 8001}, "invalid_message"),
    ({"text": "   "}, "invalid_message"),
    ({"text": "Olá", "attachment_ids": ["nao-hex"]}, "invalid_attachment"),
    ({"text": "Olá", "attachment_ids": ["a" * 32] * 6}, "invalid_attachment"),
    ({"text": "Olá", "attachment_ids": ["a" * 32]}, "invalid_attachment"),
    ({}, "invalid_input"),
])
def test_send_message_validates_before_starting_turn(started, openai, body, code):
    response = started.post("/api/v1/session/messages", json=body)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == code
    assert "x" * 100 not in response.text
    openai.assert_not_awaited()


def test_approval_answer_must_be_boolean(started):
    response = started.post("/api/v1/session/approvals/abc", json={"approved": "sim"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_input"


def test_uploaded_photo_reaches_the_model_and_is_removed_on_shutdown(open_client, configured, mcp, openai, tmp_path):
    openai.side_effect = None
    openai.return_value = ModelTurn("Entendido.")
    with open_client() as client:
        client.post("/api/v1/session", json={"workspace": str(tmp_path)})
        uploaded = client.post("/api/v1/attachments", json={"name": "foto.png", "data": png_payload()})
        assert uploaded.status_code == 201
        path, = tmp_path.glob("attachments-*/*.png")

        response = client.post("/api/v1/session/messages", json={"text": "", "attachment_ids": [uploaded.json()["id"]]})
        assert response.status_code == 202
        events, _ = collect_until(client, "turn_finished")
        user = next(event for event in events if event["event"] == "user_message")
        assert (user["text"], user["attachments"]) == ("", ["foto.png"])
        assert str(path) in openai.call_args.args[0][-1].content

    assert not path.exists()


@pytest.mark.parametrize(("body", "code"), [
    ({"name": "foto.png", "data": "bm90YW5pbWFnZQ=="}, "invalid_attachment"),
    ({"name": "foto.jpg", "data": None}, "invalid_attachment"),
    ({"name": "x" * 256 + ".png", "data": "AAAA"}, "invalid_attachment"),
])
def test_upload_rejects_invalid_images(client, body, code):
    if body["data"] is None:
        body["data"] = png_payload()

    response = client.post("/api/v1/attachments", json=body)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == code
