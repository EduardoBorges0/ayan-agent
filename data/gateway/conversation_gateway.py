"""Conversas guardadas e as suas mensagens (SQLite local)."""
import json

from config.connections.sqlite_connection import SQLiteConnect
from data.model.conversation_model import ConversationInfo, StoredConversation, StoredMessage


def _iso(timestamp: str) -> str:
    """O SQLite guarda 'AAAA-MM-DD HH:MM:SS' em UTC; a API devolve ISO 8601 com Z."""
    return timestamp.replace(" ", "T") + "Z"


class ConversationGateway:
    @staticmethod
    def create(title: str) -> int:
        with SQLiteConnect.connect() as connection:
            return connection.execute("INSERT INTO conversations (title) VALUES (?) RETURNING id", (title,)).fetchone()[0]

    @staticmethod
    def add_messages(conversation_id: int, messages: list[tuple[str, str, dict]], summary: str | None) -> None:
        """Guarda as mensagens de um turno (role, content, display) e o resumo da conversa, de uma vez."""
        with SQLiteConnect.connect() as connection:
            connection.executemany(
                "INSERT INTO conversation_messages (conversation_id, role, content, display) VALUES (?, ?, ?, ?)",
                [
                    (conversation_id, role, content, json.dumps(display, ensure_ascii=False))
                    for role, content, display in messages
                ],
            )
            connection.execute(
                "UPDATE conversations SET summary = ?, updated_at = datetime('now') WHERE id = ?",
                (summary, conversation_id),
            )

    @staticmethod
    def get(conversation_id: int) -> StoredConversation | None:
        with SQLiteConnect.connect() as connection:
            row = connection.execute(
                "SELECT id, title, summary FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if row is None:
                return None
            messages = connection.execute(
                "SELECT id, role, content, display FROM conversation_messages WHERE conversation_id = ? ORDER BY id",
                (conversation_id,),
            ).fetchall()
        return StoredConversation(
            id=row[0],
            title=row[1],
            summary=row[2],
            messages=[StoredMessage(m[0], m[1], m[2], json.loads(m[3])) for m in messages],
        )

    @staticmethod
    def latest_id() -> int | None:
        with SQLiteConnect.connect() as connection:
            row = connection.execute("SELECT id FROM conversations ORDER BY updated_at DESC, id DESC LIMIT 1").fetchone()
        return row[0] if row else None

    @staticmethod
    def list_page(limit: int, offset: int) -> tuple[list[ConversationInfo], int]:
        with SQLiteConnect.connect() as connection:
            rows = connection.execute(
                "SELECT c.id, c.title, c.created_at, c.updated_at, COUNT(m.id) FROM conversations c "
                "LEFT JOIN conversation_messages m ON m.conversation_id = c.id "
                "GROUP BY c.id ORDER BY c.updated_at DESC, c.id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            total = connection.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        return [
            ConversationInfo(id=r[0], title=r[1], created_at=_iso(r[2]), updated_at=_iso(r[3]), message_count=r[4])
            for r in rows
        ], total

    @staticmethod
    def delete(conversation_id: int) -> bool:
        with SQLiteConnect.connect() as connection:
            cursor = connection.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return cursor.rowcount > 0

    @staticmethod
    def pending_memory() -> list[tuple[int, list[StoredMessage]]]:
        """Conversas com mensagens ainda não lidas à procura de memórias, e essas mensagens."""
        with SQLiteConnect.connect() as connection:
            rows = connection.execute(
                "SELECT m.conversation_id, m.id, m.role, m.content, m.display FROM conversation_messages m "
                "JOIN conversations c ON c.id = m.conversation_id "
                "WHERE m.id > c.memory_checked_upto ORDER BY m.conversation_id, m.id"
            ).fetchall()
        pending: dict[int, list[StoredMessage]] = {}
        for conversation_id, *message in rows:
            pending.setdefault(conversation_id, []).append(
                StoredMessage(message[0], message[1], message[2], json.loads(message[3]))
            )
        return list(pending.items())

    @staticmethod
    def mark_memory_checked(conversation_id: int, upto_message_id: int) -> None:
        with SQLiteConnect.connect() as connection:
            connection.execute(
                "UPDATE conversations SET memory_checked_upto = MAX(memory_checked_upto, ?) WHERE id = ?",
                (upto_message_id, conversation_id),
            )
