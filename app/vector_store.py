"""
Локальное векторное хранилище на базе SQLite и косинусного сходства (cosine similarity).

Почему именно SQLite, а не сразу тяжёлая библиотека?
1. 0 лишних мегабайт зависимостей (всё на стандартной библиотеке Python).
2. На собеседовании ты сможешь сам объяснить формулу косинусного сходства под капотом.
3. Интерфейс хранилища отделён от остального кода — позже легко заменить на
   ChromaDB, Qdrant или PostgreSQL + pgvector без переписывания FastAPI.
"""

import json
import math
import sqlite3
from pathlib import Path


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Вычисляет косинусное сходство двух векторов (обычно от -1 до 1; выше = ближе по смыслу)."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (norm_a * norm_b)


class SQLiteVectorStore:
    """Хранит чанки и их векторы в одном файле SQLite."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    model TEXT NOT NULL,
                    embedding TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def count(self, model: str | None = None) -> int:
        with self._connect() as conn:
            if model:
                row = conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE model = ?",
                    (model,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0])

    def replace_all(self, chunks: list[dict], embeddings: list[list[float]], model: str) -> None:
        """Полностью перезаписывает индекс для указанной модели эмбеддингов."""
        if len(chunks) != len(embeddings):
            raise ValueError("Количество чанков и векторов должно совпадать")

        rows = [
            (
                chunk["id"],
                chunk["source"],
                int(chunk.get("chunk_index", 0)),
                chunk["text"],
                model,
                json.dumps(vector),
            )
            for chunk, vector in zip(chunks, embeddings)
        ]

        with self._connect() as conn:
            conn.execute("DELETE FROM chunks")
            conn.executemany(
                """
                INSERT INTO chunks (id, source, chunk_index, text, model, embedding)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

    def search(
        self,
        query_embedding: list[float],
        model: str,
        top_k: int = 2,
        min_score: float = 0.0,
    ) -> list[tuple[float, dict]]:
        """Ищет top_k ближайших по косинусному сходству чанков выше порога min_score."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, source, chunk_index, text, embedding
                FROM chunks
                WHERE model = ?
                """,
                (model,),
            ).fetchall()

        scored: list[tuple[float, dict]] = []
        for chunk_id, source, chunk_index, text, embedding_json in rows:
            vector = json.loads(embedding_json)
            score = cosine_similarity(query_embedding, vector)
            if score >= min_score:
                scored.append(
                    (
                        score,
                        {
                            "id": chunk_id,
                            "source": source,
                            "chunk_index": chunk_index,
                            "text": text,
                        },
                    )
                )

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]
