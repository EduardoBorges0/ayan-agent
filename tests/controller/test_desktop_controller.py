import base64
import io
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from controller.desktop_controller import AyanApi, DesktopRuntime
from data.model.agent_model import ModelTurn, ToolCall
from data.model.mcp_model import McpCallResult, McpConnection, McpToolInfo
from service.agent.mcp_tools import _to_agent_tool
from service.desktop_setup_service import DesktopSetupService


@pytest.fixture
def desktop(monkeypatch, tmp_path):
    monkeypatch.setattr("data.gateway.attachment_gateway.USER_CONFIG_DIR", tmp_path)
    monkeypatch.setattr("service.chat_service.settings_gateway.get_api_key", lambda: "test-key")
    monkeypatch.setattr("service.chat_service.settings_gateway.get_model", lambda: "test-model")
    monkeypatch.setattr(DesktopSetupService, "status", lambda: {"ready": True})
    monkeypatch.setattr(
        "service.agent.agent_service.MemoryService.list_memories", AsyncMock(return_value={"data": []})
    )
    monkeypatch.setattr(
        "service.agent.agent_service.MemoryService.get_summary", AsyncMock(return_value={"data": None})
    )
    monkeypatch.setattr(
        "service.agent.agent_service.PersonalityService.get_personality",
        AsyncMock(return_value={"success": True, "data": "Seja breve."}),
    )
    tool = _to_agent_tool(McpToolInfo("library", "search", "", {}), trusted=False, show_output=True)
    monkeypatch.setattr(
        "service.agent.agent_session_service.McpToolsService.connect",
        AsyncMock(return_value={"data": McpConnection([tool], {"library": 1})}),
    )
    gateway = AsyncMock(return_value=McpCallResult(text="Resultado direto", is_error=False))
    monkeypatch.setattr("service.agent.mcp_tools.McpGateway.call_tool", gateway)
    generate = AsyncMock(side_effect=[
        ModelTurn("", [ToolCall("first", "library__search", '{"query": "Jazz"}')]),
        ModelTurn("Encontrei este resultado."),
    ])
    monkeypatch.setattr("service.agent.agent_service.OpenAIGateway.generate_turn", generate)
    runtime = DesktopRuntime(approval_timeout=2)
    api = AyanApi(runtime, lambda: str(tmp_path), lambda _: None)
    assert api.start_session(str(tmp_path))["success"]
    try:
        yield api, gateway, generate, runtime
    finally:
        runtime.close()


def collect_until(api, kind):
    events = []
    while not any(event["event"] == kind for event in events):
        response = api.next_events()
        assert response["success"] and response["data"], f"Evento ausente: {kind}"
        events.extend(response["data"])
    return events


@pytest.mark.parametrize("approved", [True, False])
def test_turn_requests_explicit_approval_then_finishes(desktop, approved):
    api, gateway, _, _ = desktop
    with ThreadPoolExecutor() as executor:
        turn = executor.submit(api.send_message, "Busque jazz")
        events = collect_until(api, "approval_requested")
        approval = events[-1]
        assert [event["event"] for event in events] == [
            "session_state_changed", "turn_started", "tool_started", "approval_requested",
        ]
        assert approval["version"] == 1 and "Jazz" in approval["arguments"]
        assert api.send_message("Outra mensagem")["error"] == "turn_in_progress"
        assert api.answer_approval("wrong", True)["error"] == "approval_expired"
        gateway.assert_not_awaited()
        assert api.answer_approval(approval["id"], approved)["success"]
        assert turn.result(timeout=4)["success"]

    events = collect_until(api, "turn_finished")
    expected = ["approval_closed", "tool_finished", "assistant_message", "turn_finished"]
    if approved:
        expected.insert(2, "display_block")
        gateway.assert_awaited_once_with("library", "search", {"query": "Jazz"})
    else:
        gateway.assert_not_awaited()
    assert [event["event"] for event in events] == expected
    assert events[1]["status"] == ("completed" if approved else "refused")
    assert api.answer_approval(approval["id"], approved)["error"] == "approval_expired"


@pytest.mark.parametrize("action", ["cancel", "close", "timeout"])
def test_pending_approval_does_not_execute_after_cancel_close_or_timeout(desktop, action):
    api, gateway, _, runtime = desktop
    with ThreadPoolExecutor() as executor:
        turn = executor.submit(api.send_message, "Busque jazz")
        collect_until(api, "approval_requested")
        if action == "close":
            runtime.close()
        if action == "cancel":
            assert api.cancel_turn()["success"]
        result = turn.result(timeout=4)
    assert result["success"] == (action == "timeout")
    gateway.assert_not_awaited()


def test_upload_validates_file_data_and_cleans_up_attachment_on_close(desktop, tmp_path):
    api, _, generate, runtime = desktop
    assert api.upload_attachment("foto.png", "bm90YW5pbWFnZQ==")["error"] == "invalid_attachment"
    image = io.BytesIO()
    Image.new("RGB", (2, 2), "white").save(image, "PNG")
    payload = base64.b64encode(image.getvalue()).decode("ascii")
    assert api.upload_attachment("foto.jpg", payload)["error"] == "invalid_attachment"
    uploaded = api.upload_attachment("foto.png", payload)
    assert uploaded["success"]
    path, = tmp_path.glob("attachments-*/*.png")
    generate.side_effect = None
    generate.return_value = ModelTurn("Entendido.")
    assert api.send_message("", [uploaded["data"]["id"]])["success"]
    assert str(path) in generate.call_args.args[0][-1].content
    runtime.close()
    assert not path.exists()


def test_bridge_rejects_other_link_protocols_and_passes_http_to_browser(desktop, monkeypatch):
    api, _, _, _ = desktop
    opened = []
    monkeypatch.setattr("controller.desktop_controller.webbrowser.open", lambda url: opened.append(url) or True)
    for url in ["javascript:alert(1)", "file:///C:/test", "https://", "https://e.test\n", "https://x\\@p.test"]:
        assert api.open_link(url)["error"] == "invalid_link"
    assert api.open_link("https://example.test/result")["success"]
    assert opened == ["https://example.test/result"]
