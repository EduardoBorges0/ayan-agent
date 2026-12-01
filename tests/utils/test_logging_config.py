import logging
import sys

import pytest

from utils.logging_config import ClientDisconnectFilter


def _record_with(error: BaseException) -> logging.LogRecord:
    try:
        raise error
    except BaseException:
        exc_info = sys.exc_info()
    return logging.LogRecord(
        "asyncio", logging.ERROR, __file__, 1, "Exception in callback", None, exc_info
    )


@pytest.mark.parametrize("error", [
    ConnectionResetError(10054, "An existing connection was forcibly closed by the remote host"),
    ConnectionAbortedError(10053, "An established connection was aborted"),
])
def test_drops_client_disconnect_noise(error):
    assert ClientDisconnectFilter().filter(_record_with(error)) is False


def test_keeps_other_asyncio_errors():
    assert ClientDisconnectFilter().filter(_record_with(RuntimeError("bug real"))) is True


def test_keeps_asyncio_messages_without_exception():
    record = logging.LogRecord("asyncio", logging.WARNING, __file__, 1, "Executing took 0.2s", None, None)

    assert ClientDisconnectFilter().filter(record) is True
