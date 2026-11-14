import re

from mcp_servers.outfit_mcp.load_env import DEFAULT_MATCHES_PER_PIECE, MAX_MATCHES_PER_PIECE

_LANGUAGE = re.compile(r"^[a-z]{2}(-[A-Za-z]{2})?$")


class InvalidInputError(Exception):
    """Os argumentos da ferramenta não são válidos."""


def normalize_max_matches(value: int | None) -> int:
    if value is None:
        return DEFAULT_MATCHES_PER_PIECE
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_MATCHES_PER_PIECE:
        raise InvalidInputError(f"'max_matches' tem de ser um número de 1 a {MAX_MATCHES_PER_PIECE}.")
    return value


def normalize_language(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    language = value.strip()
    if not _LANGUAGE.match(language):
        raise InvalidInputError("'language' tem de ser um código como 'pt' ou 'pt-BR'.")
    return language
