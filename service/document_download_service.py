from pathlib import Path
from secrets import token_urlsafe
from time import monotonic

from data.gateway.document_export_gateway import find_markdown

_tickets: dict[str, tuple[str, float]] = {}


def issue_download(file: str) -> str:
    find_markdown(file)
    now = monotonic()
    for ticket, (_, expires) in list(_tickets.items()):
        if expires <= now:
            del _tickets[ticket]
    if len(_tickets) >= 256:
        raise OverflowError
    ticket = token_urlsafe(32)
    _tickets[ticket] = (file, now + 60)
    return ticket


def redeem_download(ticket: str) -> Path:
    entry = _tickets.pop(ticket, None)
    if entry is None or monotonic() >= entry[1]:
        raise FileNotFoundError
    return find_markdown(entry[0])
