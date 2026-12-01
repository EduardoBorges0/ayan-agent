from unittest.mock import AsyncMock

import pytest

from data.gateway.conversation_gateway import ConversationGateway
from data.gateway.memory_gateway import MemoryGateway
from data.gateway.openai_gateway import LLMUnavailableError
from data.model.agent_model import ModelTurn
from service import memory_learning_service
from service.conversation_service import ConversationService, make_title, to_app_messages
from service.memory_learning_service import MemoryLearningService, parse_memories


def _turn(conversation_id, user_text, reply, **assistant_display):
    ConversationGateway.add_messages(
        conversation_id,
        [
            ("user", user_text, {"text": user_text, "attachments": []}),
            ("assistant", reply, {"text": reply, "blocks": [], **assistant_display}),
        ],
        None,
    )


def test_title_comes_from_the_first_message_without_using_the_model():
    assert make_title("  Um   filme noir  para hoje ", []) == "Um filme noir para hoje"
    assert make_title("x" * 80, []) == "x" * 59 + "…"
    assert make_title("", ["a.jpg"]) == "Foto"
    assert make_title("", ["a.jpg", "b.jpg"]) == "2 fotos"


def test_conversation_is_stored_listed_newest_first_and_deleted_with_its_messages():
    first = ConversationGateway.create("Primeira")
    _turn(first, "Olá", "Olá!")
    second = ConversationGateway.create("Segunda")
    _turn(second, "Um filme?", "Chinatown.")

    listed, total = ConversationGateway.list_page(10, 0)

    assert total == 2
    assert sorted((c.title, c.message_count) for c in listed) == [("Primeira", 2), ("Segunda", 2)]
    assert {c.id for c in listed} == {first, second}
    assert listed[0].updated_at.endswith("Z")
    assert ConversationGateway.delete(first) is True
    assert ConversationGateway.get(first) is None
    assert ConversationGateway.pending_memory()[0][0] == second  # mensagens da apagada foram junto


def test_the_app_gets_messages_with_reasoning_and_cards_in_order():
    conversation_id = ConversationGateway.create("Noir")
    ConversationGateway.add_messages(
        conversation_id,
        [
            ("user", "Um noir?\n\nFoto anexada: C:\\x.jpg", {"text": "Um noir?", "attachments": ["x.jpg"]}),
            (
                "assistant",
                "cartão\n\nChinatown.",
                {
                    "text": "Chinatown.",
                    "reasoning": "Quer um noir.",
                    "reasoning_seconds": 2.4,
                    "blocks": [{"text": "cartão", "kind": "text"}],
                },
            ),
        ],
        "resumo",
    )

    stored = ConversationGateway.get(conversation_id)

    assert stored.summary == "resumo"
    assert stored.messages[0].content.endswith("C:\\x.jpg")  # o modelo vê o caminho da foto
    assert to_app_messages(stored) == [
        {"role": "user", "text": "Um noir?", "attachments": ["x.jpg"]},  # a app não
        {"role": "display", "text": "cartão", "kind": "text"},
        {"role": "assistant", "text": "Chinatown.", "reasoning": "Quer um noir.", "reasoning_seconds": 2.4},
    ]


@pytest.mark.asyncio
async def test_record_turn_creates_the_conversation_on_the_first_message():
    first = await ConversationService.record_turn(None, ("Um filme?", {"text": "Um filme?"}), ("Sim.", {"text": "Sim."}), None)
    again = await ConversationService.record_turn(
        first["data"]["id"], ("Outro?", {"text": "Outro?"}), ("Claro.", {"text": "Claro."}), "resumo"
    )

    assert first["data"]["title"] == "Um filme?"
    assert again["data"]["id"] == first["data"]["id"]
    assert len(ConversationGateway.get(first["data"]["id"]).messages) == 4


def test_parses_the_models_memory_list_and_ignores_the_rest():
    reply = "Aqui está:\n- Gosta de filmes noir.\n* Trabalha na Almovi.\n2. Prefere respostas curtas.\nNENHUMA"

    assert parse_memories(reply) == ["Gosta de filmes noir.", "Trabalha na Almovi.", "Prefere respostas curtas."]
    assert parse_memories("NENHUMA") == []
    assert parse_memories("- NENHUMA") == []
    assert parse_memories("NENHUMA.") == []


def test_accepts_memories_without_bullets_but_not_headers():
    # Resposta real do qwen3.5:4b: memórias certas, mas sem o "- " pedido.
    reply = "Gosta de filmes noir clássicos dos anos 1940.\nTrabalha com manutenção de equipamentos da Almovi."
    assert parse_memories(reply) == [
        "Gosta de filmes noir clássicos dos anos 1940.",
        "Trabalha com manutenção de equipamentos da Almovi.",
    ]
    assert parse_memories("Aqui estão:\nGosta de jazz.") == ["Gosta de jazz."]


@pytest.mark.asyncio
async def test_learns_new_facts_from_pending_conversations_once(monkeypatch):
    conversation_id = ConversationGateway.create("Noir")
    _turn(conversation_id, "Adoro filmes noir e trabalho na Almovi.", "Ótimo!")
    generate = AsyncMock(return_value=ModelTurn("- Gosta de filmes noir.\n- Trabalha na Almovi."))
    monkeypatch.setattr(memory_learning_service.OpenAIGateway, "generate_turn", generate)
    monkeypatch.setattr("service.memory_service._compact_if_needed", AsyncMock())

    result = await MemoryLearningService.learn_pending()

    assert result == {"success": True, "data": ["Gosta de filmes noir.", "Trabalha na Almovi."]}
    assert [memory.content for memory in MemoryGateway.list_all()] == result["data"]
    assert generate.await_args.kwargs["reasoning"] is False  # tarefa de fundo: sem raciocínio
    sent = generate.await_args.args[0][0].content
    assert "Adoro filmes noir" in sent
    assert "Ótimo!" not in sent  # só as mensagens do utilizador: os factos são sobre ele
    # Já foi lida: não volta a gastar o modelo com as mesmas mensagens.
    assert (await MemoryLearningService.learn_pending())["data"] == []
    assert generate.await_count == 1


@pytest.mark.asyncio
async def test_without_the_model_the_conversation_stays_pending_for_later(monkeypatch):
    conversation_id = ConversationGateway.create("Noir")
    _turn(conversation_id, "Adoro noir.", "Ótimo!")
    monkeypatch.setattr(
        memory_learning_service.OpenAIGateway, "generate_turn", AsyncMock(side_effect=LLMUnavailableError("parado"))
    )

    result = await MemoryLearningService.learn_pending()

    assert result["success"] is False
    assert ConversationGateway.pending_memory()[0][0] == conversation_id


@pytest.mark.asyncio
async def test_a_known_fact_is_not_saved_twice(monkeypatch):
    MemoryGateway.add("Gosta de filmes noir.")
    conversation_id = ConversationGateway.create("Noir")
    _turn(conversation_id, "Adoro noir.", "Ótimo!")
    monkeypatch.setattr(
        memory_learning_service.OpenAIGateway,
        "generate_turn",
        AsyncMock(return_value=ModelTurn("- gosta de filmes noir.")),
    )

    assert (await MemoryLearningService.learn_pending())["data"] == []
    assert len(MemoryGateway.list_all()) == 1
