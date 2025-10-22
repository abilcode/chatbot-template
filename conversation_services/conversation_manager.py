import psycopg2
from psycopg2.extras import RealDictCursor
import json
from datetime import datetime
from typing import List, Dict, Optional


class ConversationManager:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 5431,
        user: str = "postgres",
        password: str = "postgres",
        database: str = "chat_pg_template"
    ):
        """Initialize conversation manager with PostgreSQL database"""
        self.connection_params = {
            "host": host,
            "port": port,
            "user": user,
            "password": password,
            "database": database
        }

        self._init_db()

    def _get_connection(self):
        """Create a new database connection"""
        return psycopg2.connect(**self.connection_params)

    def _init_db(self):
        """Initialize database schema"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id SERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata JSONB,
                UNIQUE(conversation_id, timestamp)
            )
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_user_id
            ON conversations(user_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversation_id
            ON conversations(conversation_id)
        """)

        conn.commit()
        cursor.close()
        conn.close()

    def save_message(
        self,
        user_id: str,
        conversation_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict] = None
    ):
        """Save a single message to the conversation history"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO conversations (user_id, conversation_id, role, content, metadata)
            VALUES (%s, %s, %s, %s, %s)
        """, (
            user_id,
            conversation_id,
            role,
            content,
            json.dumps(metadata) if metadata else None
        ))

        conn.commit()
        cursor.close()
        conn.close()

    def get_conversation_history(
        self,
        conversation_id: str,
        limit: Optional[int] = None
    ) -> List[Dict]:
        """Retrieve conversation history by conversation_id"""
        conn = self._get_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)

        query = """
            SELECT user_id, role, content, timestamp, metadata
            FROM conversations
            WHERE conversation_id = %s
            ORDER BY timestamp ASC
        """

        if limit:
            query += f" LIMIT {limit}"

        cursor.execute(query, (conversation_id,))
        rows = cursor.fetchall()
        cursor.close()
        conn.close()

        return [
            {
                "user_id": row["user_id"],
                "role": row["role"],
                "content": row["content"],
                "timestamp": row["timestamp"].isoformat() if row["timestamp"] else None,
                "metadata": row["metadata"]
            }
            for row in rows
        ]

    def get_user_conversations(self, user_id: str) -> List[str]:
        """Get all conversation IDs for a user"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT DISTINCT conversation_id
            FROM conversations
            WHERE user_id = %s
            ORDER BY MAX(timestamp) DESC
        """, (user_id,))

        rows = cursor.fetchall()
        cursor.close()
        conn.close()

        return [row[0] for row in rows]

    def delete_conversation(self, conversation_id: str):
        """Delete a conversation by ID"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            DELETE FROM conversations
            WHERE conversation_id = %s
        """, (conversation_id,))

        conn.commit()
        cursor.close()
        conn.close()

    def delete_user_conversations(self, user_id: str):
        """Delete all conversations for a user"""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            DELETE FROM conversations
            WHERE user_id = %s
        """, (user_id,))

        conn.commit()
        cursor.close()
        conn.close()

    def search_conversations(
        self,
        user_id: str,
        query: str,
        limit: int = 50
    ) -> List[Dict]:
        """Search conversations by content"""
        conn = self._get_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)

        cursor.execute("""
            SELECT conversation_id, role, content, timestamp
            FROM conversations
            WHERE user_id = %s AND content ILIKE %s
            ORDER BY timestamp DESC
            LIMIT %s
        """, (user_id, f"%{query}%", limit))

        rows = cursor.fetchall()
        cursor.close()
        conn.close()

        return [
            {
                "conversation_id": row["conversation_id"],
                "role": row["role"],
                "content": row["content"],
                "timestamp": row["timestamp"].isoformat() if row["timestamp"] else None
            }
            for row in rows
        ]