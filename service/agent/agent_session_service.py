import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from pydantic import ValidationError

from data.model.agent_model import Approval, ToolContext
from data.model.attachment_model import DocumentAttachment
from data.model.chat_model import MAX_HISTORY_MESSAGES, ChatMessage
from data.model.conversation_model import StoredConversation
from data.model.mcp_model import McpConnection
from service.agent.agent_service import AgentService
from service.agent.computer_tools import initial_approved_folders
from service.agent.mcp_tools import McpToolsService
from service.conversation_service import ConversationService
from service.conversation_summary_service import ConversationSummaryService
from service.memory_service import MemoryService
from service.personality_service import PersonalityService


class AgentSessionService:
    def __init__(self, context: ToolContext):
        self.context = context
        self._history: list[ChatMessage] = []
        self._summary: str | None = None
        self._recent_pdfs: dict[str, DocumentAttachment] = {}
        # Conversa guardada a que este histórico pertence (None até à primeira mensagem ser guardada).
        self.conversation_id: int | None = None

    @staticmethod
    async def connect(workspace: Path, confirm: Approval) -> tuple["AgentSessionService", McpConnection]:
        connection = (await McpToolsService.connect())["data"]
        context = ToolContext(
            workspace, confirm, initial_approved_folders(workspace), session_tools=tuple(connection.tools)
        )
        return AgentSessionService(context), connection

    @staticmethod
    async def disconnect() -> None:
        await McpToolsService.disconnect()

    def new_conversation(self) -> None:
        self._history.clear()
        self._recent_pdfs.clear()
        self._summary = None
        self.conversation_id = None

    def load(self, conversation: StoredConversation) -> None:
        """Retoma uma conversa guardada: o modelo volta a ver o histórico e o resumo."""
        self._recent_pdfs.clear()
        self._history = [
            ChatMessage.model_construct(role=message.role, content=message.content)
            for message in conversation.messages
        ]
        self._summary = conversation.summary
        self.conversation_id = conversation.id

    async def send_message(
        self,
        text: str,
        progress: Callable | None = None,
        photos: tuple[Path, ...] = (),
        shown: tuple[str, list[str]] | None = None,
        *,
        documents: dict[str, DocumentAttachment] | None = None,
    ) -> dict:
        """Envia uma mensagem ao agente e guarda o turno. `shown` é o que o utilizador escreveu e os
        nomes dos anexos, como a app os mostra (o texto enviado ao modelo pode ser outro)."""
        try:
            message = ChatMessage(role="user", content=text)
        except ValidationError:
            return {"success": False, "error": "invalid_message"}
        if photos:
            paths = "\n".join(f"Foto anexada: {path}" for path in photos)
            message = message.model_copy(update={"content": f"{text}\n\n{paths}"})
        if documents:
            self._recent_pdfs = {
                identifier: item for identifier, item in documents.items() if item.path.suffix.lower() == ".pdf"
            }
            document_names = json.dumps(
                {identifier: item.name for identifier, item in documents.items()}, ensure_ascii=False
            )
            message = message.model_copy(
                update={"content": f"{message.content}\n\nDocumentos anexados (ID: nome): {document_names}"}
            )

        history = [*self._history, message]
        summary = self._summary
        compacted = await ConversationSummaryService.compact(history, summary)
        if compacted["success"]:
            history = compacted["data"].messages
            summary = compacted["data"].summary

        # Junta o que a app vai mostrar desta resposta (raciocínio, cartões) para o guardar com ela.
        reasoning: list[str] = []
        reasoning_seconds = 0.0
        blocks: list[dict] = []

        def track(event: str, **data) -> None:
            nonlocal reasoning_seconds
            if event == "reasoning_delta":
                reasoning.append(data["text"])
            elif event == "reasoning_finished":
                reasoning_seconds += data["seconds"]
            elif event == "display_block":
                blocks.append(data)
            if progress is not None:
                progress(event, **data)

        options = {"progress": track} if progress is not None or documents or self._recent_pdfs else {}
        user_text, attachments = shown if shown is not None else (text, [])
        context = replace(
            self.context, documents=documents or {}, user_text=user_text, recent_pdf_documents=self._recent_pdfs
        )
        result = await AgentService.reply(
            history[-MAX_HISTORY_MESSAGES:], context, conversation_summary=summary, **options
        )
        if not result["success"]:
            return result

        reply = result["data"]
        content = "\n\n".join(part for part in (*reply.displays, reply.reply.strip()) if part)
        self._history = [*history, ChatMessage.model_construct(role="assistant", content=content)]
        self._summary = summary

        saved = await ConversationService.record_turn(
            self.conversation_id,
            (message.content, {"text": user_text, "attachments": attachments}),
            (
                content,
                {
                    "text": reply.reply.strip(),
                    "reasoning": "".join(reasoning).strip() or None,
                    "reasoning_seconds": round(reasoning_seconds, 1) or None,
                    "blocks": blocks,
                },
            ),
            summary,
        )
        if saved["success"]:
            self.conversation_id = saved["data"]["id"]
            result["conversation"] = saved["data"]
        return result

    @staticmethod
    async def list_memories() -> dict:
        summary = (await MemoryService.get_summary())["data"]
        memories = (await MemoryService.list_memories())["data"]
        return {"success": True, "data": {"summary": summary, "memories": memories}}

    @staticmethod
    async def forget_memory(memory_id: int) -> dict:
        return await MemoryService.forget(memory_id)

    @staticmethod
    async def get_personality() -> dict:
        return await PersonalityService.get_personality()

    @staticmethod
    async def update_personality(text: str) -> dict:
        return await PersonalityService.update_personality(text)

    def list_tools(self) -> list[dict]:
        return [
            {
                "name": tool.definition.name,
                "approved": tool.definition.name in self.context.approved_tools,
                "requires_approval": tool.requires_approval,
            }
            for tool in self.context.session_tools
        ]
