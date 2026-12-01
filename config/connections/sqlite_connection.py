import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager

from load_env import AYAN_DB_PATH

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS memory_summary (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    content TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    summary TEXT,
    -- Última mensagem já lida à procura de memórias (0 = nenhuma).
    memory_checked_upto INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS conversation_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    -- O que o modelo vê no histórico.
    content TEXT NOT NULL,
    -- JSON com o que a app mostra (texto, fotos, raciocínio, cartões).
    display TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS conversation_messages_by_conversation
    ON conversation_messages (conversation_id, id);
"""


class SQLiteConnect:
    @staticmethod
    @contextmanager
    def connect() -> Iterator[sqlite3.Connection]:
        AYAN_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(AYAN_DB_PATH, timeout=5)
        try:
            connection.execute("PRAGMA foreign_keys = ON")  # apagar uma conversa apaga as mensagens
            connection.executescript(_SCHEMA)
            yield connection
            connection.commit()
        finally:
            connection.close()
