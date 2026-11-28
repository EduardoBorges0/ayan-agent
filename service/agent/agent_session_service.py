from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from data.model.agent_model import Approval, ToolContext
from data.model.chat_model import MAX_HISTORY_MESSAGES, ChatMessage
from data.model.mcp_model import McpConnection
from service.agent.agent_service import AgentService
from service.agent.computer_tools import initial_approved_folders
from service.agent.mcp_tools import McpToolsService
from service.conversation_summary_service import ConversationSummaryService
from service.memory_service import MemoryService
from service.personality_service import PersonalityService


class AgentSessionService:
    def __init__(self, context: ToolContext):
        self.context = context
        self._history: list[ChatMessage] = []
        self._summary: str | None = None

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
        self._summary = None

    async def send_message(self, text: str, progress: Callable | None = None, photos: tuple[Path, ...] = ()) -> dict:
        try:
            message = ChatMessage(role="user", content=text)
        except ValidationError:
            return {"success": False, "error": "invalid_message"}
        if photos:
            paths = "\n".join(f"Foto anexada: {path}" for path in photos)
            message = message.model_copy(update={"content": f"{text}\n\n{paths}"})

        history = [*self._history, message]
        summary = self._summary
        compacted = await ConversationSummaryService.compact(history, summary)
        if compacted["success"]:
            history = compacted["data"].messages
            summary = compacted["data"].summary

        options = {"progress": progress} if progress is not None else {}
        result = await AgentService.reply(history[-MAX_HISTORY_MESSAGES:], self.context, conversation_summary=summary, **options)
        if result["success"]:
            reply = result["data"]
            shown = "\n\n".join(part for part in (*reply.displays, reply.reply.strip()) if part)
            self._history = [*history, ChatMessage.model_construct(role="assistant", content=shown)]
            self._summary = summary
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
