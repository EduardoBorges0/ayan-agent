import asyncio
from concurrent.futures import CancelledError
from dataclasses import asdict, is_dataclass
from threading import Lock, Thread
from urllib.parse import urlsplit
import webbrowser

from data.model.attachment_model import MAX_ATTACHMENT_DATA_LENGTH
from service.agent.agent_session_service import AgentSessionService
from service.desktop_session_service import DesktopSessionService, failure, success
from service.desktop_setup_service import DesktopSetupService

VERSION = 1


def _response(result: dict) -> dict:
    return {"version": VERSION, **result}


class DesktopRuntime:
    """Owns the loop used by the bridge and the MCP stdio sessions."""

    def __init__(self, approval_timeout: float = 120):
        self._loop = asyncio.new_event_loop()
        self._thread = Thread(target=self._loop.run_forever, name="ayan-desktop")
        self._gate = Lock()
        self._closing = False
        self._calls: set[asyncio.Task] = set()
        self._events: asyncio.Queue = asyncio.Queue()
        self.session = DesktopSessionService(self._emit, approval_timeout)
        self._thread.start()

    def _emit(self, event: str, **data) -> None:
        self._events.put_nowait({"version": VERSION, "event": event, **data})

    async def next_events(self) -> dict:
        try:
            events = [await asyncio.wait_for(self._events.get(), timeout=15)]
        except TimeoutError:
            return success([])
        while not self._events.empty():
            events.append(self._events.get_nowait())
        return success(events)

    async def _execute(self, operation, args) -> dict:
        task = asyncio.current_task()
        self._calls.add(task)
        try:
            return await operation(*args)
        finally:
            self._calls.discard(task)

    def call(self, operation, *args) -> dict:
        with self._gate:
            if self._closing:
                return _response(failure("session_closed"))
            pending = asyncio.run_coroutine_threadsafe(self._execute(operation, args), self._loop)
        try:
            return _response(pending.result())
        except CancelledError:
            return _response(failure("session_closed"))
        except Exception:
            return _response(failure("unexpected_error"))

    async def _shutdown(self) -> None:
        calls = tuple(self._calls)
        for task in calls:
            task.cancel()
        await asyncio.gather(*calls, return_exceptions=True)
        await self._loop.shutdown_default_executor()
        await self.session.close()
        await self._loop.shutdown_asyncgens()

    def close(self) -> None:
        with self._gate:
            if self._closing:
                return
            self._closing = True
            pending = asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
        try:
            pending.result()
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join()
            self._loop.close()


class AyanApi:
    def __init__(self, runtime: DesktopRuntime, pick_folder, window_action):
        self._runtime = runtime
        self._session = runtime.session
        self._pick_folder = pick_folder
        self._window_action = window_action

    def next_events(self):
        return self._runtime.call(self._runtime.next_events)

    def start_session(self, workspace=None):
        if workspace is not None and (not isinstance(workspace, str) or not workspace.strip()):
            return _response(failure("invalid_workspace"))
        return self._runtime.call(self._session.start_session, workspace)

    def send_message(self, text, attachment_ids=None):
        if not isinstance(text, str) or len(text) > 8000:
            return _response(failure("invalid_message"))
        ids = [] if attachment_ids is None else attachment_ids
        if not isinstance(ids, list) or len(ids) > 5 or any(not isinstance(i, str) or len(i) != 32 for i in ids):
            return _response(failure("invalid_attachment"))
        if not text.strip() and not ids:
            return _response(failure("invalid_message"))
        return self._runtime.call(self._session.send_message, text.strip() or "Analise a foto anexada.", ids)

    def cancel_turn(self):
        return self._runtime.call(self._session.cancel_turn)

    def answer_approval(self, approval_id, approved):
        if not isinstance(approval_id, str) or type(approved) is not bool:
            return _response(failure("invalid_input"))
        return self._runtime.call(self._session.answer_approval, approval_id, approved)

    def new_conversation(self):
        return self._runtime.call(self._session.new_conversation)

    def list_memories(self):
        result = self._runtime.call(AgentSessionService.list_memories)
        if result["success"]:
            result["data"]["memories"] = [asdict(memory) for memory in result["data"]["memories"]]
        return result

    def forget_memory(self, memory_id):
        if type(memory_id) is not int or not 0 < memory_id < 2**63:
            return _response(failure("invalid_input"))
        result = self._runtime.call(AgentSessionService.forget_memory, memory_id)
        if result["success"] and is_dataclass(result["data"]):
            result["data"] = asdict(result["data"])
        return result

    def get_personality(self):
        return self._runtime.call(AgentSessionService.get_personality)

    def update_personality(self, text):
        if not isinstance(text, str):
            return _response(failure("invalid_input"))
        return self._runtime.call(AgentSessionService.update_personality, text)

    def list_tools(self):
        return self._runtime.call(self._session.list_tools)

    def get_setup_status(self):
        async def status():
            return success(DesktopSetupService.status())

        return self._runtime.call(status)

    def list_models(self, key=""):
        if not isinstance(key, str) or len(key) > 2048:
            return _response(failure("invalid_input"))
        return self._runtime.call(DesktopSetupService.models, key.strip())

    def save_setup(self, values):
        fields = {"openai", "model", "tmdb", "lastfm", "serpapi"}
        if not isinstance(values, dict) or set(values) - fields or any(
            not isinstance(value, str) or len(value) > 2048 for value in values.values()
        ):
            return _response(failure("invalid_input"))
        return self._runtime.call(self._session.save_setup, {key: value.strip() for key, value in values.items()})

    def upload_attachment(self, name, data):
        if not isinstance(name, str) or len(name) > 255 or not isinstance(data, str) or len(data) > MAX_ATTACHMENT_DATA_LENGTH:
            return _response(failure("invalid_attachment"))
        return self._runtime.call(self._session.upload_attachment, name, data)

    def pick_workspace(self):
        return _response(success(self._pick_folder()))

    def window_action(self, action):
        if action not in ("minimize", "maximize", "restore", "close"):
            return _response(failure("invalid_input"))
        self._window_action(action)
        return _response(success())

    def open_link(self, url):
        if not isinstance(url, str) or any(character.isspace() or ord(character) < 32 for character in url):
            return _response(failure("invalid_link"))
        try:
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.hostname or "\\" in parts.netloc:
                return _response(failure("invalid_link"))
        except ValueError:
            return _response(failure("invalid_link"))
        return _response(success() if webbrowser.open(url) else failure("browser_unavailable"))
