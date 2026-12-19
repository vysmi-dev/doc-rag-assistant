"""
Шаг 2 для RAG: поиск самых подходящих чанков по вопросу пользователя (Retriever).

Пока используем простой поиск по совпадению слов (token overlap),
чтобы понять саму механику RAG без лишней магии.
Позже заменим это на векторный поиск (embeddings + ChromaDB) —
интерфейс функции search() при этом останется почти таким же.
"""

import re
from pathlib import Path

from app.chunker import build_chunks

STOP_WORDS = {
    "что", "как", "где", "когда", "если", "или", "для", "при", "под",
    "над", "без", "это", "все", "его", "она", "они", "так", "уже",
    "нет", "там", "тут", "был", "быть", "может", "нужно", "надо",
}


def tokenize(text: str) -> set[str]:
    """Приводит текст к нижнему регистру и выделяет значимые слова/команды."""
    words = re.findall(r"[a-zа-яё0-9_-]+", text.lower())
    return {
        word for word in words
        if len(word) >= 3 and word not in STOP_WORDS
    }


def search_chunks(query: str, chunks: list[dict], top_k: int = 2) -> list[tuple[float, dict]]:
    """
    Возвращает top_k самых подходящих чанков с оценкой релевантности (от 0 до 1).
    Если совпадений нет, возвращает пустой список.
    """
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    scored: list[tuple[float, dict]] = []
    for chunk in chunks:
        chunk_tokens = tokenize(chunk["text"])
        overlap = query_tokens & chunk_tokens
        if overlap:
            # Доля слов из вопроса, которые нашлись в чанке
            score = len(overlap) / len(query_tokens)
            scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    chunks = build_chunks(project_root / "data")

    test_questions = [
        "Не открываются сайты, но 8.8.8.8 пингуется, что делать?",
        "Как правильно оформить баг-репорт?",
        "Сколько стоит подписка на тариф Pro?",
    ]

    for question in test_questions:
        print(f"Вопрос: {question}")
        results = search_chunks(question, chunks, top_k=2)
        if not results:
            print("  -> Подходящих фрагментов не найдено (честный отказ, без выдумок!)\n")
            continue
        for score, item in results:
            preview = item["text"].replace("\n", " ")[:110]
            print(f"  -> [{item['id']}] score={score:.2f} | {preview}...")
        print()
