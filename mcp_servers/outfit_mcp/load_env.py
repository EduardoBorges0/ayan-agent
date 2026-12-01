import os

SERPAPI_API_KEY = (os.getenv("SERPAPI_API_KEY") or "").strip()
OPENAI_API_KEY = (os.getenv("OPENAI_API_KEY") or "").strip()
OPENAI_MODEL = (os.getenv("OPENAI_MODEL") or "").strip()

SERPAPI_SEARCH_URL = "https://serpapi.com/search.json"
SERPAPI_IMAGE_URL = "https://serpapi.com/image"
SERPAPI_ACCOUNT_URL = "https://serpapi.com/account"
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"

SERPAPI_TIMEOUT_SECONDS = float(os.getenv("SERPAPI_TIMEOUT_SECONDS", "60"))
OPENAI_TIMEOUT_SECONDS = float(os.getenv("OPENAI_VISION_TIMEOUT_SECONDS", "60"))
HTTP_MAX_ATTEMPTS = 3
HTTP_RETRY_BACKOFF_SECONDS = 0.5
USER_AGENT = "ayan-outfit-mcp/1.0"

# Foto original: tamanho máximo do ficheiro e lado maior enviado ao modelo de visão.
# Limite local de leitura de fotos. A API do Ayan valida o seu próprio limite de upload.
MAX_PHOTO_BYTES = 20 * 1024 * 1024
DETECTION_MAX_SIDE = 1536
DETECTION_MAX_OUTPUT_TOKENS = 4000

# Recortes: a API de upload da SerpApi aceita no máximo 500 KB (deixa-se margem).
MAX_PIECES = 6
CROP_MAX_SIDE = 1024
CROP_MAX_BYTES = 450_000
CROP_MIN_SIDE = 64
CROP_PADDING = 0.06

SEARCH_CONCURRENCY = 3
# O agente corta qualquer chamada MCP aos 60 s (MCP_TIMEOUT_SECONDS): o pedido inteiro tem de acabar antes.
TIME_BUDGET_SECONDS = float(os.getenv("OUTFIT_TIME_BUDGET_SECONDS", "50"))
DEFAULT_MATCHES_PER_PIECE = 5
MAX_MATCHES_PER_PIECE = 10
