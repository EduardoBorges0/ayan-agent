import asyncio
import logging
import sqlite3

from data.gateway.conversation_gateway import ConversationGateway
from data.model.conversation_model import StoredConversation

logger = logging.getLogger(__name__)

MAX_TITLE_LENGTH = 60
# Ao abrir uma conversa longa, a app recebe só as últimas mensagens (o modelo usa o resumo para o resto).
MAX_LOADED_MESSAGES = 200


def make_title(text: str, attachments: list[str]) -> str:
    """Título a partir da primeira mensagem: imediato e sem gastar o modelo."""
    text = " ".join(text.split())
    if not text:
        return "Foto" if len(attachments) <= 1 else f"{len(attachments)} fotos"
    return text if len(text) <= MAX_TITLE_LENGTH else text[: MAX_TITLE_LENGTH - 1].rstrip() + "…"


def to_app_messages(conversation: StoredConversation) -> list[dict]:
    """Mensagens no formato que a app usa para reconstruir o chat (evento conversation_loaded)."""
    shown: list[dict] = []
    for message in conversation.messages[-MAX_LOADED_MESSAGES:]:
        display = message.display
        if message.role == "user":
            shown.append({"role": "user", "text": display.get("text", ""), "attachments": display.get("attachments", [])})
            continue
        shown.extend({"role": "display", **block} for block in display.get("blocks", []))
        if display.get("text"):
            entry = {"role": "assistant", "text": display["text"]}
            if display.get("reasoning"):
                entry["reasoning"] = display["reasoning"]
            if display.get("reasoning_seconds"):
                entry["reasoning_seconds"] = display["reasoning_seconds"]
            shown.append(entry)
    return shown


class ConversationService:
    @staticmethod
    async def record_turn(
        conversation_id: int | None,
        user: tuple[str, dict],
        assistant: tuple[str, dict],
        summary: str | None,
    ) -> dict:
        """Guarda um turno (mensagem do utilizador e resposta). Cria a conversa na primeira mensagem."""
        try:
            if conversation_id is None:
                title = make_title(user[1].get("text", ""), user[1].get("attachments", []))
                conversation_id = await asyncio.to_thread(ConversationGateway.create, title)
            else:
                title = None
            await asyncio.to_thread(
                ConversationGateway.add_messages,
                conversation_id,
                [("user", *user), ("assistant", *assistant)],
                summary,
            )
        except sqlite3.Error as exc:
            # Não guardar não deve estragar a resposta que o utilizador já tem no ecrã.
            logger.warning("Não foi possível guardar a conversa: %s", exc)
            return {"success": False, "error": "conversation_not_saved"}
        return {"success": True, "data": {"id": conversation_id, "title": title}}

    @staticmethod
    async def load(conversation_id: int) -> dict:
        conversation = await asyncio.to_thread(ConversationGateway.get, conversation_id)
        if conversation is None:
            return {"success": False, "error": "conversation_not_found"}
        return {"success": True, "data": conversation}

    @staticmethod
    async def latest() -> StoredConversation | None:
        latest_id = await asyncio.to_thread(ConversationGateway.latest_id)
        return None if latest_id is None else await asyncio.to_thread(ConversationGateway.get, latest_id)

    @staticmethod
    async def list_page(limit: int, offset: int) -> dict:
        conversations, total = await asyncio.to_thread(ConversationGateway.list_page, limit, offset)
        return {"success": True, "data": {"conversations": conversations, "total": total}}

    @staticmethod
    async def delete(conversation_id: int) -> dict:
        if not await asyncio.to_thread(ConversationGateway.delete, conversation_id):
            return {"success": False, "error": "conversation_not_found"}
        return {"success": True, "data": None}
