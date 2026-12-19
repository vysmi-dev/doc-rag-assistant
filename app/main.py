"""
Шаг 3 для RAG: HTTP API на FastAPI.

Позволяет отправлять вопросы и смотреть найденные чанки через браузер (Swagger UI на /docs)
или Postman. Позже в эндпоинт /ask мы подключим вызов LLM API для генерации связного ответа.
"""

from pathlib import Path

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from app.chunker import build_chunks
from app.retriever import search_chunks

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

app = FastAPI(
    title="doc-rag-assistant",
    description="Учебный RAG-сервис для ответов по локальным документам со ссылкой на источник.",
    version="0.1.0",
)

# Загружаем и режем документы один раз при старте сервиса
CHUNKS = build_chunks(DATA_DIR)


class SourceChunk(BaseModel):
    id: str
    source: str
    score: float
    text: str


class AskResponse(BaseModel):
    question: str
    found: bool
    answer: str
    sources: list[SourceChunk] = Field(default_factory=list)


@app.get("/health")
def health_check() -> dict:
    """Проверка, что сервер живой и документы загружены."""
    return {"status": "ok", "chunks_loaded": len(CHUNKS)}


@app.get("/chunks")
def list_chunks() -> dict:
    """Возвращает список всех загруженных чанков."""
    return {"count": len(CHUNKS), "items": CHUNKS}


@app.get("/ask", response_model=AskResponse)
def ask_question(
    q: str = Query(..., min_length=3, description="Вопрос к базе знаний"),
    top_k: int = Query(2, ge=1, le=5, description="Сколько фрагментов вернуть"),
) -> AskResponse:
    """Ищет подходящие фрагменты в документах и возвращает ответ с источниками."""
    results = search_chunks(q, CHUNKS, top_k=top_k)

    if not results:
        return AskResponse(
            question=q,
            found=False,
            answer="В базе знаний не найдено подходящих фрагментов для ответа на этот вопрос.",
            sources=[],
        )

    sources = [
        SourceChunk(
            id=chunk["id"],
            source=chunk["source"],
            score=round(score, 2),
            text=chunk["text"],
        )
        for score, chunk in results
    ]

    # Временный ответ до подключения LLM API: показываем лучший найденный фрагмент
    best = sources[0]
    return AskResponse(
        question=q,
        found=True,
        answer=f"Найден релевантный фрагмент в файле {best.source} (позже здесь будет ответ от LLM):\n\n{best.text}",
        sources=sources,
    )
