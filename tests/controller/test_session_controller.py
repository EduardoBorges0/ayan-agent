import asyncio
import base64
import io
import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from data.gateway import knowledge_gateway, settings_gateway
from data.gateway.openai_gateway import LLMUnavailableError, OpenAIGateway
from data.model.agent_model import ModelTurn, ToolCall
from data.model.mcp_model import McpCallResult, McpConnection, McpToolInfo
from service.agent.mcp_tools import _to_agent_tool
from service import knowledge_service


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


@pytest.mark.parametrize("method", ["local", "azure", "refused", "unrequested"])
def test_pdf_extraction_saves_and_serves_markdown(started, openai, monkeypatch, tmp_path, method):
    export_root = tmp_path / "AyanDocumentos"
    monkeypatch.setattr("data.gateway.document_export_gateway.export_directory", lambda: export_root)
    endpoint = "https://test-ayan.cognitiveservices.azure.com"
    settings = started.put("/api/v1/setup/azure-document", json={"endpoint": endpoint, "api_key": "secret"})
    assert settings.json() == {"configured": True, "endpoint": endpoint}
    assert started.get("/api/v1/setup/azure-document").json() == settings.json()

    azure_requests = []

    def azure_response(request):
        azure_requests.append(request)
        assert request.headers["Ocp-Apim-Subscription-Key"] == "secret"
        assert request.url.params["api-version"] == "2024-11-30"
        if request.method == "POST":
            assert request.content.startswith(b"%PDF")
            assert request.url.params["pages"] == "1"
            result_url = f"{endpoint}/documentintelligence/documentModels/prebuilt-read/analyzeResults/test-id"
            return httpx.Response(202, headers={"Operation-Location": result_url})
        return httpx.Response(200, json={
            "status": "succeeded",
            "analyzeResult": {"pages": [{"pageNumber": 1, "lines": [{"content": "Texto reconhecido"}]}]},
        })

    http_client = httpx.AsyncClient
    monkeypatch.setattr(
        "data.gateway.azure_document_gateway.httpx.AsyncClient",
        lambda **kwargs: http_client(transport=httpx.MockTransport(azure_response), **kwargs),
    )
    pdf = started.post("/api/v1/attachments", json={
        "name": "Relatório.pdf", "data": base64.b64encode(_pdf_with_text()).decode("ascii"),
    })
    assert pdf.status_code == 201
    identifier = pdf.json()["id"]
    args = json.dumps({"attachment_id": identifier, "method": "local" if method == "local" else "azure"})
    cursor = 0
    if method == "azure":
        openai.side_effect = [ModelTurn("Posso extrair localmente ou usar Azure.")]
        assert started.post("/api/v1/session/messages", json={
            "text": "Quais são as opções?", "attachment_ids": [identifier],
        }).status_code == 202
        _, cursor = collect_until(started, "turn_finished")
    openai.side_effect = [
        ModelTurn("", [ToolCall("pdf", "extract_pdf_markdown", args)]), ModelTurn("Pronto."),
    ]
    assert started.post("/api/v1/session/messages", json={
        "text": "Use Azure" if method in {"azure", "refused"} else "Extraia o texto",
        "attachment_ids": [] if method == "azure" else [identifier],
    }).status_code == 202
    prior_events = []
    if method in {"azure", "refused"}:
        prior_events, cursor = collect_until(started, "approval_requested", cursor)
        approval = prior_events[-1]
        assert "Relatório.pdf" in approval["arguments"]
        assert "pode cobrar" in approval["arguments"]
        assert azure_requests == []
        assert started.post(
            f"/api/v1/session/approvals/{approval['id']}", json={"approved": method == "azure"},
        ).status_code == 204
    events, _ = collect_until(started, "turn_finished", cursor)
    blocks = [event for event in prior_events + events if event["event"] == "display_block"]
    if method in {"refused", "unrequested"}:
        assert azure_requests == []
        assert blocks == []
        assert not export_root.exists()
        return

    assert len(azure_requests) == (2 if method == "azure" else 0)
    block, = blocks
    assert block["kind"] == "document_export"
    assert block["file"] == "Relatório/Relatório.md"
    markdown = (export_root / block["file"]).read_text(encoding="utf-8")
    assert "## Página 1" in markdown
    assert ("Texto reconhecido" if method == "azure" else "Ataque com um dado.") in markdown
    response = started.post("/api/v1/documents/download", json={"file": block["file"]})
    url = f"/api/v1/documents/download/{response.json()['ticket']}"
    del started.headers["Authorization"]
    download = started.get(url)
    assert download.text == markdown
    assert download.headers["content-disposition"].startswith("attachment;")
    assert started.get(url).status_code == 404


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


def _pdf_with_text():
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 20 Td (Ataque com um dado.) Tj ET")
    page.replace_contents(stream)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.fixture
def pinecone_protocol(request):
    return getattr(request, "param", "records")


@pytest.fixture
def pinecone(monkeypatch, pinecone_protocol):
    requests = []
    records = {}

    def respond(request):
        requests.append(request)
        assert request.headers["Api-Key"] == "test-key"
        api_version = request.headers["X-Pinecone-Api-Version"]
        if request.url == "https://api.pinecone.io/indexes/manual":
            if pinecone_protocol == "documents":
                schema = {"fields": {"chunk_text": {"embed": {"model": "llama-text-embed-v2"}}}}
                return httpx.Response(200, json={
                    "host": "index.svc.pinecone.io",
                    **({"schema": schema} if api_version == "2026-07" else {}),
                })
            return httpx.Response(200, json={
                "host": "index.svc.pinecone.io",
                "embed": {"field_map": {"text": "chunk_text"}},
            })
        if request.url == "https://index.svc.pinecone.io/describe_index_stats":
            return httpx.Response(200, json={"namespaces": {}})
        assert request.url.host == "index.svc.pinecone.io"
        if pinecone_protocol == "documents":
            if request.url.path.startswith("/records/namespaces/ayan-test/"):
                assert api_version == "2025-10"
                return httpx.Response(400, json={
                    "error": {"code": "INVALID_ARGUMENT", "message": "This index has a document schema, use the documents API."},
                })
            assert api_version == "2026-07"
            assert request.url.path.startswith("/namespaces/ayan-test/documents/")
            body = json.loads(request.content)
            if request.url.path.endswith("/upsert"):
                assert request.headers["Content-Type"] == "application/json"
                for record in body["documents"]:
                    records[record["_id"]] = record
                return httpx.Response(202, json={"upserted_count": len(body["documents"])})
            assert body["score_by"] == [{
                "type": "embed", "fields": ["chunk_text"], "query": "Como funciona o ataque no manual?",
            }]
            assert body["include_fields"] == ["chunk_text", "source", "page", "section"]
            return httpx.Response(200, json={"matches": [{"_score": 0.9, **record} for record in records.values()]})

        assert api_version == "2025-10"
        assert request.url.path.startswith("/records/namespaces/ayan-test/")
        if request.url.path.endswith("/upsert"):
            assert request.headers["Content-Type"] == "application/x-ndjson"
            for line in request.content.splitlines():
                record = json.loads(line)
                records[record["_id"]] = record
            return httpx.Response(201)

        body = json.loads(request.content)
        text = body["query"]["inputs"]["text"]
        assert text == "Como funciona o ataque no manual?"
        hits = [
            {"_id": identifier, "_score": 0.9, "fields": {key: fields[key] for key in body["fields"] if key in fields}}
            for identifier, fields in records.items()
        ]
        return httpx.Response(200, json={"result": {"hits": hits}})

    client_class = httpx.AsyncClient
    monkeypatch.setattr(knowledge_gateway, "PINECONE_NAMESPACE", "ayan-test")
    monkeypatch.setattr(
        "data.gateway.knowledge_gateway.httpx.AsyncClient",
        lambda **kwargs: client_class(transport=httpx.MockTransport(respond), **kwargs),
    )
    return requests, records


@pytest.fixture
def pinecone_from_env(pinecone, monkeypatch):
    monkeypatch.setattr(settings_gateway, "PINECONE_API_KEY", "test-key")
    monkeypatch.setattr(settings_gateway, "PINECONE_INDEX_HOST", "index.svc.pinecone.io")
    return pinecone


@pytest.mark.parametrize("index", ["manual", "https://index.svc.pinecone.io/"])
def test_save_pinecone_then_index_document_without_a_chat_session(client, pinecone, index, tmp_path):
    requests, records = pinecone
    setup = "/api/v1/setup/pinecone"
    route = "/api/v1/attachments/index"
    file = {"name": "manual.pdf", "data": base64.b64encode(_pdf_with_text()).decode()}
    assert client.get(setup).json()["configured"] is False
    assert client.post(route, json=file).json()["error"]["code"] == "pinecone_setup_required"
    assert not requests

    saved = client.put(setup, json={"api_key": "test-key", "index": index})
    assert saved.status_code == 200
    assert saved.json() == client.get(setup).json() == {
        "configured": True,
        "key_configured": True,
        "key_from_env": False,
        "index": index,
        "index_from_env": False,
    }
    assert client.put(setup, json={"index": "https://example.org"}).json()["error"]["code"] == "invalid_pinecone_index"
    assert client.get(setup).json() == saved.json()
    empty = {"name": "empty.txt", "data": "ICAg"}
    assert client.post(route, json=empty).json()["error"]["code"] == "document_text_unavailable"

    for _ in range(2):
        response = client.post(route, json=file)
        assert response.status_code == 200
        assert response.json() == {"chunks": 1}

    record, = records.values()
    assert record["source"] == "manual.pdf"
    assert record["page"] == 1
    assert record["chunk_text"] == "Ataque com um dado."
    assert len(requests) == 3
    assert not list(tmp_path.glob("attachments-*"))


_INDEX_PATH = "/api/v1/attachments/index-path"


@pytest.mark.parametrize("pinecone_protocol", ["records", "documents"], indirect=True)
@pytest.mark.parametrize(("suffix", "metadata"), [
    (".PDF", {"page": 1}),
    (".MD", {"section": "Combate"}),
    (".TXT", {}),
])
def test_index_and_search_supported_formats(client, pinecone, tmp_path, suffix, metadata):
    _, records = pinecone
    original = tmp_path / f"Manual de teste{suffix}"
    if suffix == ".PDF":
        original.write_bytes(_pdf_with_text())
    else:
        original.write_text(
            "# Combate\n\nAtaque com um dado." if suffix == ".MD" else "Ataque com um dado.",
            encoding="utf-8-sig",
        )
    assert client.put("/api/v1/setup/pinecone", json={"api_key": "test-key", "index": "manual"}).status_code == 200

    pending = client.post(_INDEX_PATH, json={"path": f'"{original}"'})
    assert pending.status_code == 201
    approval = pending.json()
    assert approval["path"] == str(original)
    result = client.post(f"{_INDEX_PATH}/{approval['id']}", json={"approved": True})
    assert result.status_code == 200
    assert result.json() == {"chunks": 1}

    record, = records.values()
    assert record["source"] == original.name
    assert "Ataque com um dado." in record["chunk_text"]
    for field, value in metadata.items():
        assert record[field] == value
    matches = asyncio.run(knowledge_gateway.KnowledgeGateway.search("Como funciona o ataque no manual?"))
    assert matches == [{"score": 0.9, **{field: value for field, value in record.items() if field != "_id"}}]


def test_index_path_reads_a_large_original_only_after_approval(client, pinecone_from_env, tmp_path, monkeypatch):
    requests, records = pinecone_from_env
    original = tmp_path / "Livro do jogador.pdf"
    pdf = _pdf_with_text()
    with original.open("wb") as file:
        file.write(pdf)
        # The final footer still points to the cross-reference table in the original PDF.
        file.seek(21 * 1024 * 1024)
        file.write(pdf[pdf.rindex(b"startxref"):])

    opened = []
    resolve = knowledge_service.resolve_local_document

    def observe_open(path):
        opened.append(path)
        return resolve(path)

    monkeypatch.setattr(knowledge_service, "resolve_local_document", observe_open)
    pending = client.post(_INDEX_PATH, json={"path": original.as_posix()})
    assert pending.status_code == 201
    approval = pending.json()
    assert approval["path"] == str(original)
    assert not opened and not requests

    decision_path = f"{_INDEX_PATH}/{approval['id']}"
    result = client.post(decision_path, json={"approved": True})
    assert result.status_code == 200
    assert result.json() == {"chunks": 1}
    assert client.post(decision_path, json={"approved": True}).status_code == 409

    record, = records.values()
    assert record["source"] == original.name
    assert record["chunk_text"] == "Ataque com um dado."
    assert record["page"] == 1
    assert opened == [original]
    assert len(requests) == 1
    assert not list(tmp_path.glob("attachments-*"))


def test_refusal_and_expiration_never_open_the_original(client, pinecone_from_env, tmp_path, monkeypatch):
    requests, _ = pinecone_from_env
    original = tmp_path / "privado.txt"
    original.write_text("Trecho privado.", encoding="utf-8")
    monkeypatch.setattr("service.knowledge_service.resolve_local_document", Mock(
        side_effect=AssertionError("Uma leitura precisa de permissão ativa."),
    ))
    now = 0
    monkeypatch.setattr("service.index_approval_service.monotonic", lambda: now)

    first = client.post(_INDEX_PATH, json={"path": str(original)}).json()
    rejected = f"{_INDEX_PATH}/{first['id']}"
    refusal = client.post(rejected, json={"approved": False})
    assert refusal.status_code == 200 and refusal.json() is None
    assert client.post(rejected, json={"approved": True}).status_code == 409

    second = client.post(_INDEX_PATH, json={"path": str(original)}).json()
    now = 301
    assert client.post(f"{_INDEX_PATH}/{second['id']}", json={"approved": True}).status_code == 409
    assert not requests


def test_path_validation_and_missing_file(client, pinecone_from_env, tmp_path):
    assert client.post(_INDEX_PATH, json={"path": "livro.pdf"}).status_code == 422
    assert client.post(_INDEX_PATH, json={"path": str(tmp_path / "filme.mp4")}).status_code == 422
    pending = client.post(_INDEX_PATH, json={"path": str(tmp_path / "ausente.pdf")})
    assert pending.status_code == 201
    response = client.post(f"{_INDEX_PATH}/{pending.json()['id']}", json={"approved": True})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "local_document_unavailable"


@pytest.mark.parametrize(("suffix", "mode", "location"), [
    ("md", "prepared_text", {"section": "Combate"}),
    ("pdf", "extract", {"page": 1}),
])
def test_index_uploaded_book_and_search_from_chat(started, openai, pinecone_from_env, suffix, mode, location):
    requests, records = pinecone_from_env
    book = _pdf_with_text() if suffix == "pdf" else b"# Combate\n\nAtaque com um dado."
    filename = f"manual.{suffix}"
    uploaded = started.post(
        "/api/v1/attachments", json={"name": filename, "data": base64.b64encode(book).decode()},
    )
    assert uploaded.status_code == 201
    identifier = uploaded.json()["id"]

    def index_turn(messages, instructions, tools, rounds, **_options):
        assert identifier in messages[-1].content
        assert "Ataque com um dado." not in messages[-1].content
        assert "index_knowledge_document" in {tool.name for tool in tools}
        if rounds:
            assert "Indexei 1" in rounds[-1].results[0].output
            return ModelTurn("Manual indexado.")
        arguments = json.dumps({"attachment_id": identifier, "mode": mode})
        return ModelTurn("", [ToolCall("index", "index_knowledge_document", arguments)])

    openai.side_effect = index_turn
    prompt = "Extraia e coloque no Pinecone." if mode == "extract" else "Faça o chunking e envie ao Pinecone."
    payload = {"text": prompt, "attachment_ids": [identifier]}
    assert started.post("/api/v1/session/messages", json=payload).status_code == 202
    _, cursor = collect_until(started, "turn_finished")
    assert started.post("/api/v1/session/messages", json=payload).status_code == 202
    _, cursor = collect_until(started, "turn_finished", cursor)
    record, = records.values()
    assert len(requests) == 2
    assert record["source"] == filename
    assert "Ataque com um dado." in record["chunk_text"]
    assert {key: record[key] for key in location} == location

    def search_turn(messages, instructions, tools, rounds, **_options):
        assert "por iniciativa própria" in instructions
        assert "index_knowledge_document" not in {tool.name for tool in tools}
        if rounds:
            assert filename in rounds[-1].results[0].output
            return ModelTurn(f"Ataque com um dado, segundo {filename}.")
        arguments = json.dumps({"query": messages[-1].content})
        return ModelTurn("", [ToolCall("search", "search_knowledge", arguments)])

    openai.side_effect = search_turn
    assert started.post("/api/v1/session/messages", json={"text": "Como funciona o ataque no manual?"}).status_code == 202
    events, _ = collect_until(started, "turn_finished", cursor)
    assert filename in next(event["text"] for event in events if event["event"] == "assistant_message")
    assert requests[-1].url.path.endswith("/search")


def test_chat_saves_a_reference_note_verbatim(started, openai, pinecone_from_env):
    _, records = pinecone_from_env
    note = "Itens para a viagem: lanterna, mapa e pilhas."
    openai.side_effect = [
        ModelTurn("", [
            ToolCall("invented", "save_knowledge_note", json.dumps({"text": "Levar um fogão."})),
            ToolCall("literal", "save_knowledge_note", json.dumps({"text": note})),
        ]),
        ModelTurn("Lista guardada."),
    ]
    assert started.post("/api/v1/session/messages", json={"text": note}).status_code == 202
    collect_until(started, "turn_finished")
    record, = records.values()
    assert record["chunk_text"] == note
    assert record["source"] == "Anotação pessoal"
    assert "trecho literal" in openai.call_args.args[3][-1].results[0].output
