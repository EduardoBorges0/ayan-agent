import asyncio
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from data.gateway.attachment_gateway import AttachmentGateway
from data.model.mcp_model import McpConnection
from service.agent.agent_session_service import AgentSessionService
from service.chat_service import ChatService
from service.desktop_setup_service import DesktopSetupService


def success(data=None) -> dict:
    return {"success": True, "data": data}


def failure(error: str) -> dict:
    return {"success": False, "error": error}


class DesktopSessionService:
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
            if not DesktopSetupService.status()["ready"]:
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
        self._session = session
        self._emit("session_state_changed", **self._state())

    def _state(self) -> dict:
        return {
            "workspace": str(self._workspace),
            "servers": self._connection.servers,
            "warnings": self._connection.warnings,
            "tools": self._session.list_tools() if self._session else [],
        }

    async def list_tools(self) -> dict:
        return success(self._state())

    async def save_setup(self, values: dict[str, str]) -> dict:
        if self._turn is not None or self._configuring:
            return failure("session_busy")
        self._configuring = True
        try:
            result = await DesktopSetupService.save(values)
            if result["success"]:
                await self._connect(preserve_history=True)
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
        if self._turn is not None:
            return failure("turn_in_progress")
        if self._configuring:
            return failure("session_busy")
        if self._session is None:
            return failure("setup_required")
        try:
            photos = self._attachments.paths(attachment_ids)
        except KeyError:
            return failure("invalid_attachment")

        self._turn = asyncio.current_task()
        self._emit("turn_started")
        try:
            result = await self._session.send_message(text, self._emit, photos)
            if result["success"]:
                reply = result["data"].reply.strip()
                if reply:
                    self._emit("assistant_message", text=reply)
                return success()
            self._emit("turn_failed", error=result["error"])
            return {**failure(result["error"]), "reported": True}
        except asyncio.CancelledError:
            self._emit("turn_cancelled")
            return {**failure("turn_cancelled"), "reported": True}
        except Exception:
            self._emit("turn_failed", error="unexpected_error")
            return {**failure("unexpected_error"), "reported": True}
        finally:
            self._turn = None
            self._emit("turn_finished")

    async def cancel_turn(self) -> dict:
        if self._turn is not None:
            self._turn.cancel()
        return success()

    async def new_conversation(self) -> dict:
        if self._turn is not None or self._configuring:
            return failure("session_busy")
        if self._session:
            self._session.new_conversation()
        return success()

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
        try:
            await AgentSessionService.disconnect()
        finally:
            try:
                await ChatService.close()
            finally:
                self._attachments.close()
