import functools
from collections.abc import Awaitable, Callable
from typing import Any

from mcp_servers.outfit_mcp.data.model.outfit_errors import (
    NoGarmentsError,
    PhotoError,
    ProviderRejectedError,
    ProviderUnavailableError,
)
from mcp_servers.outfit_mcp.service.outfit_input import InvalidInputError


def _rejected(exc: ProviderRejectedError) -> dict:
    if exc.kind == "invalid_api_key":
        return {"success": False, "error": f"{exc.provider}_key_rejected"}
    if exc.kind == "rate_limited":
        return {"success": False, "error": "rate_limited", "detail": exc.message or exc.provider}
    kind = "vision_failed" if exc.provider == "openai" else "search_failed"
    return {"success": False, "error": kind, "detail": exc.message}


def outfit_operation(func: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[dict]]:
    """Converte o resultado/exceções de um método de service no formato
    {"success": True, "data": ...} ou {"success": False, "error": <código>, "detail": ...}.
    """

    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> dict:
        try:
            data = await func(*args, **kwargs)
        except InvalidInputError as exc:
            return {"success": False, "error": "invalid_input", "detail": str(exc)}
        except PhotoError as exc:
            return {"success": False, "error": "invalid_photo", "detail": exc.reason}
        except NoGarmentsError as exc:
            return {"success": False, "error": "no_garments", "detail": exc.detail}
        except ProviderRejectedError as exc:
            return _rejected(exc)
        except ProviderUnavailableError as exc:
            return {"success": False, "error": "unavailable", "detail": f"{exc.provider}: {exc.reason}"}
        return {"success": True, "data": data}

    return wrapper
