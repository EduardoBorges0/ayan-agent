import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

APP_ENV = os.getenv("APP_ENV", "development")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
AYAN_API_TOKEN = os.getenv("AYAN_API_TOKEN", "")
CORS_ORIGINS = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "").split(",") if origin.strip()]

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")
OPENAI_TIMEOUT_SECONDS = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "30"))
OPENAI_MAX_RETRIES = int(os.getenv("OPENAI_MAX_RETRIES", "2"))
OPENAI_MAX_OUTPUT_TOKENS = int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "1024"))

# Ollama (modelos locais). Endereço por omissão quando o utilizador não indica outro na configuração.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# Modelos locais são mais lentos a responder do que a OpenAI, sobretudo no primeiro pedido (carregam o modelo).
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180"))
# Quanto tempo o Ollama mantém o modelo carregado sem uso. Por omissão o Ollama usa 5 min e a
# mensagem seguinte esperava ~9 s a recarregá-lo (medido); com o modelo já carregado responde em 0,2 s.
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
# Janela para instruções, histórico e ferramentas. Zero usa a configuração do Ollama.
AYAN_OLLAMA_NUM_CTX = int(os.getenv("AYAN_OLLAMA_NUM_CTX", "16384"))
# Com o raciocínio ligado o modelo gasta muitos tokens antes de responder: limite maior.
OLLAMA_THINKING_MAX_TOKENS = int(os.getenv("OLLAMA_THINKING_MAX_TOKENS", "8192"))

USER_CONFIG_DIR = Path(os.getenv("APPDATA") or Path.home() / ".config") / "ayan"
AYAN_DB_PATH = USER_CONFIG_DIR / "ayan.db"
AGENT_COMMAND_TIMEOUT_SECONDS = int(os.getenv("AGENT_COMMAND_TIMEOUT_SECONDS", "120"))
APPROVAL_TIMEOUT_SECONDS = float(os.getenv("APPROVAL_TIMEOUT_SECONDS", "120"))
MCP_CONFIG_PATH = USER_CONFIG_DIR / "mcp.json"
PERSONALITY_PATH = USER_CONFIG_DIR / "personality.md"
TMDB_API_KEY = os.getenv("TMDB_API_KEY")
LASTFM_API_KEY = os.getenv("LASTFM_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")
MCP_TIMEOUT_SECONDS = float(os.getenv("MCP_TIMEOUT_SECONDS", "60"))
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "").strip()
PINECONE_INDEX_HOST = os.getenv("PINECONE_INDEX_HOST", "").strip()
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "ayan-knowledge").strip() or "ayan-knowledge"
