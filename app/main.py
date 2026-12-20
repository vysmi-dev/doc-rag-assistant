"""
Шаг 3–4 для RAG: HTTP API на FastAPI с опциональным вызовом LLM API.

Позволяет отправлять вопросы и смотреть найденные чанки через браузер (Swagger UI на /docs)
или Postman. Если в .env заданы LLM_BASE_URL и LLM_MODEL, эндпоинт /ask отправляет
найденные фрагменты в языковую модель и возвращает связный ответ со ссылкой на источник.
"""

from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app.chunker import build_chunks
from app.config import get_settings
from app.llm import generate_rag_answer
from app.retriever import search_chunks

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

app = FastAPI(
    title="doc-rag-assistant",
    description="Учебный RAG-сервис для ответов по локальным документам со ссылкой на источник.",
    version="0.2.0",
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
    mode: Literal["llm", "retrieval_only", "no_match"]
    answer: str
    sources: list[SourceChunk] = Field(default_factory=list)


@app.get("/health")
def health_check() -> dict:
    """Проверка, что сервер живой, документы загружены и настроена ли LLM."""
    settings = get_settings()
    return {
        "status": "ok",
        "chunks_loaded": len(CHUNKS),
        "llm_configured": settings.is_llm_configured,
        "llm_model": settings.llm_model or None,
    }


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
            mode="no_match",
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
    matched_chunks = [chunk for _, chunk in results]
    settings = get_settings()

    if settings.is_llm_configured:
        try:
            answer = generate_rag_answer(q, matched_chunks, settings)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Ошибка при обращении к LLM API: {exc}",
            ) from exc
        return AskResponse(
            question=q,
            found=True,
            mode="llm",
            answer=answer,
            sources=sources,
        )

    # Запасной режим, если .env ещё не заполнен: возвращаем лучший найденный фрагмент
    best = sources[0]
    return AskResponse(
        question=q,
        found=True,
        mode="retrieval_only",
        answer=(
            f"LLM пока не настроена (заполни .env). Лучший фрагмент из файла {best.source}:\n\n"
            f"{best.text}"
        ),
        sources=sources,
    )
