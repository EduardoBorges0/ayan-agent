import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from data.gateway.attachment_gateway import AttachmentGateway
from data.model.attachment_model import DocumentAttachment
from data.model.mcp_model import McpConnection
from service.agent.agent_session_service import AgentSessionService
from service.chat_service import ChatService
from data.model.conversation_model import StoredConversation
from service.conversation_service import ConversationService, to_app_messages
from service.credentials_service import CredentialsService
from service.memory_learning_service import MemoryLearningService
from service.ollama_runtime_service import OllamaRuntimeService
from service.setup_service import SetupService

logger = logging.getLogger(__name__)

PHOTO_ONLY_PROMPT = "Analise a foto anexada."

# Memória automática: espera a conversa ficar parada antes de usar o modelo, para não a atrasar.
LEARN_AFTER_IDLE_SECONDS = 60.0
LEARN_AFTER_SWITCH_SECONDS = 5.0  # ao mudar de conversa, a anterior já terminou
LEARN_AFTER_START_SECONDS = 30.0  # ao arrancar, o que ficou por ler da última vez


def success(data=None) -> dict:
    return {"success": True, "data": data}


def failure(error: str) -> dict:
    return {"success": False, "error": error}


class SessionService:
    def __init__(self, emit: Callable, approval_timeout: float = 120):
        self._emit = emit
        self._approval_timeout = approval_timeout
        self._workspace = Path.cwd()
        self._attachments = AttachmentGateway()
        self._attachment_lock = asyncio.Lock()
        self._session: AgentSessionService | None = None
        self._connection = McpConnection()
        self._turn: asyncio.Task | None = None
        self._approval: tuple[str, asyncio.Future] | None = None
        self._warm_up: asyncio.Task | None = None  # guardada para a tarefa não ser recolhida a meio
        self._learning: asyncio.Task | None = None  # memória automática agendada
        self._configuring = False

    async def start_session(self, workspace: str | None = None) -> dict:
        if self._turn is not None or self._configuring:
            return failure("session_busy")
        self._configuring = True
        try:
            folder = Path(workspace).resolve(strict=True) if workspace else self._workspace
            if not folder.is_dir():
                return failure("invalid_workspace")
            self._workspace = folder
            if not SetupService.status()["ready"]:
                return failure("setup_required")
            if self._session is None or folder != self._session.context.workspace:
                await self._connect()
            return success(self._state())
        except (OSError, ValueError):
            return failure("invalid_workspace")
        finally:
            self._configuring = False

    async def _connect(self, preserve_history: bool = False) -> None:
        previous, self._session = self._session, None
        await AgentSessionService.disconnect()
        await ChatService.configure_from_settings()
        session, self._connection = await AgentSessionService.connect(self._workspace, self._confirm)
        if preserve_history and previous is not None:
            previous.context = session.context
            session = previous
        elif previous is not None:
            self._emit("conversation_reset")
        self._session = session
        self._emit("session_state_changed", **self._state())
        if previous is None:
            # Primeiro arranque do backend: retoma a última conversa, como se nunca tivesse fechado.
            if latest := await ConversationService.latest():
                self._show_conversation(latest)
            # E lê o que ficou por ler da última vez à procura de memórias.
            self._schedule_learning(LEARN_AFTER_START_SECONDS)

    def _state(self) -> dict:
        return {
            "workspace": str(self._workspace),
            "servers": self._connection.servers,
            "warnings": self._connection.warnings,
            "tools": self._session.list_tools() if self._session else [],
        }

    async def state(self) -> dict:
        return success(self._state())

    async def save_setup(self, values: dict[str, str]) -> dict:
        if self._turn is not None or self._configuring:
            return failure("session_busy")
        self._configuring = True
        try:
            result = await SetupService.save(values)
            if result["success"]:
                await self._connect(preserve_history=True)
                if CredentialsService.get_provider() == "ollama":
                    # Carrega o modelo escolhido já, em segundo plano, para a próxima mensagem sair logo.
                    self._warm_up = asyncio.create_task(
                        OllamaRuntimeService.warm_up(CredentialsService.get_ollama_url(), CredentialsService.get_model())
                    )
            return result
        finally:
            self._configuring = False

    async def upload_attachment(self, name: str, encoded: str) -> dict:
        try:
            async with self._attachment_lock:
                identifier = await asyncio.to_thread(self._attachments.save, name, encoded)
        except ValueError:
            return failure("invalid_attachment")
        return success({"id": identifier})

    async def send_message(self, text: str, attachment_ids: list[str]) -> dict:
        if not text.strip() and not attachment_ids:
            return failure("invalid_message")
        if self._turn is not None:
            return failure("turn_in_progress")
        if self._configuring:
            return failure("session_busy")
        if self._session is None:
            return failure("setup_required")
        try:
            documents = self._attachments.documents(attachment_ids)
            photos = self._attachments.paths([identifier for identifier in attachment_ids if identifier not in documents])
            names = self._attachments.names(attachment_ids)
        except KeyError:
            return failure("invalid_attachment")

        # A memória automática não compete com a conversa pelo modelo: volta a agendar-se no fim do turno.
        self._cancel_learning()
        self._emit("user_message", text=text.strip(), attachments=names)
        self._emit("turn_started")
        default_prompt = "O utilizador anexou um documento sem indicar o que fazer." if documents else PHOTO_ONLY_PROMPT
        self._turn = asyncio.create_task(
            self._run_turn(self._session, text.strip() or default_prompt, photos, (text.strip(), names), documents)
        )
        self._turn.add_done_callback(self._finish_turn)
        return success()

    async def _run_turn(
        self,
        session: AgentSessionService,
        text: str,
        photos: tuple[Path, ...],
        shown: tuple[str, list[str]],
        documents: dict[str, DocumentAttachment],
    ) -> None:
        if CredentialsService.get_provider() == "ollama":
            # Se o Ollama parou (ou o PC reiniciou), arranca-o antes de responder.
            running = await OllamaRuntimeService.ensure_running(CredentialsService.get_ollama_url())
            if not running["success"]:
                self._emit("turn_failed", error=running["error"])
                return
        try:
            options = {"documents": documents} if documents else {}
            result = await session.send_message(text, self._emit, photos, shown, **options)
        except Exception:
            logger.exception("Erro inesperado durante o turno.")
            self._emit("turn_failed", error="unexpected_error")
            return
        if not result["success"]:
            self._emit("turn_failed", error=result["error"])
            return
        if reply := result["data"].reply.strip():
            self._emit("assistant_message", text=reply)
        if saved := result.get("conversation"):
            self._emit("conversation_updated", **saved)

    def _finish_turn(self, turn: asyncio.Task) -> None:
        if turn.cancelled():
            self._emit("turn_cancelled")
        self._turn = None
        self._emit("turn_finished")
        self._schedule_learning(LEARN_AFTER_IDLE_SECONDS)

    def _schedule_learning(self, delay: float) -> None:
        """Agenda a memória automática para daqui a `delay` s (substitui o agendamento anterior)."""
        self._cancel_learning()
        if self._session is not None:
            self._learning = asyncio.create_task(self._learn_after(delay))

    def _cancel_learning(self) -> None:
        if self._learning is not None and not self._learning.done():
            self._learning.cancel()
        self._learning = None

    async def _learn_after(self, delay: float) -> None:
        await asyncio.sleep(delay)
        if self._turn is not None:
            return  # recomeçou uma conversa entretanto: o fim desse turno volta a agendar
        try:
            result = await MemoryLearningService.learn_pending()
        except Exception:
            logger.exception("Erro na memória automática.")
            return
        if result["data"]:
            self._emit("memories_learned", memories=result["data"])

    async def cancel_turn(self) -> dict:
        if self._turn is not None:
            self._turn.cancel()
        return success()

    async def new_conversation(self) -> dict:
        if self._turn is not None or self._configuring:
            return failure("session_busy")
        if self._session:
            self._session.new_conversation()
        self._emit("conversation_reset")
        # A conversa que ficou para trás é lida já à procura de memórias.
        self._schedule_learning(LEARN_AFTER_SWITCH_SECONDS)
        return success()

    async def open_conversation(self, conversation_id: int) -> dict:
        if self._turn is not None or self._configuring:
            return failure("session_busy")
        if self._session is None:
            return failure("setup_required")
        loaded = await ConversationService.load(conversation_id)
        if not loaded["success"]:
            return loaded
        self._show_conversation(loaded["data"])
        self._schedule_learning(LEARN_AFTER_SWITCH_SECONDS)
        return success()

    async def delete_conversation(self, conversation_id: int) -> dict:
        if self._turn is not None or self._configuring:
            return failure("session_busy")
        deleted = await ConversationService.delete(conversation_id)
        if deleted["success"] and self._session and self._session.conversation_id == conversation_id:
            self._session.new_conversation()
            self._emit("conversation_reset")
        return deleted

    def _show_conversation(self, conversation: StoredConversation) -> None:
        self._session.load(conversation)
        self._emit(
            "conversation_loaded",
            id=conversation.id,
            title=conversation.title,
            messages=to_app_messages(conversation),
        )

    async def _confirm(self, description: str) -> bool:
        identifier = uuid4().hex
        decision = asyncio.get_running_loop().create_future()
        self._approval = (identifier, decision)
        prompt, _, details = description.partition("\n")
        self._emit("approval_requested", id=identifier, prompt=prompt, arguments=details.strip())
        try:
            return await asyncio.wait_for(decision, self._approval_timeout)
        except TimeoutError:
            return False
        finally:
            self._approval = None
            self._emit("approval_closed", id=identifier)

    async def answer_approval(self, identifier: str, approved: bool) -> dict:
        if self._approval is None or self._approval[0] != identifier or self._approval[1].done():
            return failure("approval_expired")
        self._approval[1].set_result(approved)
        return success()

    async def close(self) -> None:
        self._cancel_learning()
        if self._turn is not None:
            self._turn.cancel()
            await asyncio.gather(self._turn, return_exceptions=True)
        try:
            await AgentSessionService.disconnect()
        finally:
            try:
                await ChatService.close()
            finally:
                self._attachments.close()
