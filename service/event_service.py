import asyncio
from collections import deque

EVENT_VERSION = 1
# O raciocínio ao vivo gera dezenas de eventos por turno: o buffer tem de guardar várias conversas.
MAX_BUFFERED_EVENTS = 2000


class EventService:
    def __init__(self, capacity: int = MAX_BUFFERED_EVENTS):
        self._events: deque[dict] = deque(maxlen=capacity)
        self._seq = 0
        self._arrived = asyncio.Event()

    def emit(self, event: str, **data) -> None:
        self._seq += 1
        self._events.append({"seq": self._seq, "version": EVENT_VERSION, "event": event, **data})
        self._arrived.set()
        self._arrived = asyncio.Event()

    async def read(self, cursor: int, timeout: float) -> dict:
        if cursor > self._seq:
            cursor = 0
        if cursor == self._seq and timeout > 0:
            try:
                await asyncio.wait_for(self._arrived.wait(), timeout)
            except TimeoutError:
                pass
        events = [event for event in self._events if event["seq"] > cursor]
        return {"success": True, "data": {"events": events, "next_cursor": self._seq}}
