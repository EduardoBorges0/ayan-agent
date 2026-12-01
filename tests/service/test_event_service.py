import asyncio

import pytest

from service.event_service import MAX_BUFFERED_EVENTS, EventService


def names(result):
    return [event["event"] for event in result["data"]["events"]]


@pytest.mark.asyncio
async def test_waiting_reader_wakes_when_an_event_arrives():
    events = EventService()
    reader = asyncio.create_task(events.read(0, timeout=10))
    await asyncio.sleep(0)

    events.emit("turn_started")

    result = await asyncio.wait_for(reader, 1)
    assert names(result) == ["turn_started"]
    assert result["data"]["next_cursor"] == 1


@pytest.mark.asyncio
async def test_every_waiting_reader_receives_the_same_event():
    events = EventService()
    readers = [asyncio.create_task(events.read(0, timeout=10)) for _ in range(3)]
    await asyncio.sleep(0)

    events.emit("turn_finished")

    results = await asyncio.wait_for(asyncio.gather(*readers), 1)
    assert [names(result) for result in results] == [["turn_finished"]] * 3


@pytest.mark.asyncio
async def test_buffer_keeps_only_the_latest_events_and_reports_current_cursor():
    events = EventService()
    for number in range(MAX_BUFFERED_EVENTS + 100):
        events.emit("tool_started", id=str(number))

    result = await events.read(0, timeout=0)

    seqs = [event["seq"] for event in result["data"]["events"]]
    assert seqs == list(range(101, MAX_BUFFERED_EVENTS + 101))
    assert result["data"]["next_cursor"] == MAX_BUFFERED_EVENTS + 100
