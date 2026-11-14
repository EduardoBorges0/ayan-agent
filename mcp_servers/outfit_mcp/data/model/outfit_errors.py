class PhotoError(Exception):
    """A foto não pôde ser usada (caminho inválido, formato não suportado, demasiado grande...)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class NoGarmentsError(Exception):
    """O modelo de visão não encontrou nenhuma peça de roupa utilizável na foto."""

    def __init__(self, detail: str | None = None):
        super().__init__(detail or "nenhuma peça de roupa encontrada")
        self.detail = detail


class ProviderRejectedError(Exception):
    """O serviço externo respondeu, mas recusou o pedido.

    `provider`: "openai" ou "serpapi". `kind`: "invalid_api_key", "rate_limited" ou "api_error".
    """

    def __init__(self, provider: str, kind: str, message: str = ""):
        super().__init__(message or kind)
        self.provider = provider
        self.kind = kind
        self.message = message


class ProviderUnavailableError(Exception):
    """Não foi possível obter uma resposta utilizável do serviço externo (rede, timeout, 5xx)."""

    def __init__(self, provider: str, reason: str):
        super().__init__(reason)
        self.provider = provider
        self.reason = reason
