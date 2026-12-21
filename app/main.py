"""
HTTP API на FastAPI для RAG-ассистента по локальным документам.

Поддерживает:
  - поиск по смыслу (векторный индекс в SQLite + OpenAI-совместимые эмбеддинги),
    с автоматическим откатом на поиск по ключевым словам, если EMBEDDING_MODEL не задана;
  - генерацию связного ответа через LLM API со ссылкой на источник;
  - переиндексацию папки data/ через POST /reindex без перезапуска сервера.
"""

from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app.chunker import build_chunks
from app.config import Settings, get_settings
from app.embeddings import get_embeddings
from app.llm import generate_rag_answer
from app.retriever import search_chunks
from app.vector_store import SQLiteVectorStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INDEX_PATH = PROJECT_ROOT / "index" / "vectors.db"

app = FastAPI(
    title="doc-rag-assistant",
    description="Учебный RAG-сервис для ответов по локальным документам со ссылкой на источник.",
    version="0.3.0",
)

CHUNKS = build_chunks(DATA_DIR)
VECTOR_STORE = SQLiteVectorStore(INDEX_PATH)


class SourceChunk(BaseModel):
    id: str
    source: str
    score: float
    text: str


class AskResponse(BaseModel):
    question: str
    found: bool
    mode: Literal["llm", "retrieval_only", "no_match"]
    search_mode: Literal["vector", "keyword"]
    answer: str
    sources: list[SourceChunk] = Field(default_factory=list)


def _reindex_documents(settings: Settings) -> int:
    """Перечитывает папку data/ и строит векторный индекс для текущей модели эмбеддингов."""
    global CHUNKS
    CHUNKS = build_chunks(DATA_DIR)
    if not settings.is_embedding_configured:
        return len(CHUNKS)

    texts = [chunk["text"] for chunk in CHUNKS]
    vectors = get_embeddings(texts, settings)
    VECTOR_STORE.replace_all(CHUNKS, vectors, model=settings.embedding_model)
    return len(CHUNKS)


@app.get("/health")
def health_check() -> dict:
    """Проверка состояния сервиса, загруженных чанков и настроенных моделей."""
    settings = get_settings()
    indexed_count = (
        VECTOR_STORE.count(model=settings.embedding_model)
        if settings.is_embedding_configured
        else 0
    )
    return {
        "status": "ok",
        "chunks_loaded": len(CHUNKS),
        "llm_configured": settings.is_llm_configured,
        "llm_model": settings.llm_model or None,
        "embedding_configured": settings.is_embedding_configured,
        "embedding_model": settings.embedding_model or None,
        "vectors_indexed": indexed_count,
    }


@app.get("/chunks")
def list_chunks() -> dict:
    """Возвращает список всех загруженных чанков."""
    return {"count": len(CHUNKS), "items": CHUNKS}


@app.post("/reindex")
def reindex() -> dict:
    """Перечитывает data/ и при настроенной модели эмбеддингов пересобирает векторный индекс."""
    settings = get_settings()
    try:
        count = _reindex_documents(settings)
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ошибка при построении эмбеддингов: {exc}",
        ) from exc

    return {
        "status": "ok",
        "chunks_loaded": count,
        "vectors_indexed": (
            VECTOR_STORE.count(model=settings.embedding_model)
            if settings.is_embedding_configured
            else 0
        ),
        "embedding_model": settings.embedding_model or None,
    }


@app.get("/ask", response_model=AskResponse)
def ask_question(
    q: str = Query(..., min_length=3, description="Вопрос к базе знаний"),
    top_k: int = Query(2, ge=1, le=5, description="Сколько фрагментов вернуть"),
) -> AskResponse:
    """Ищет подходящие фрагменты (векторно или по словам) и формирует ответ с источниками."""
    settings = get_settings()

    if settings.is_embedding_configured:
        search_mode: Literal["vector", "keyword"] = "vector"
        try:
            if VECTOR_STORE.count(model=settings.embedding_model) == 0:
                _reindex_documents(settings)
            query_vector = get_embeddings([q], settings)[0]
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Ошибка при обращении к API эмбеддингов: {exc}",
            ) from exc

        results = VECTOR_STORE.search(
            query_vector,
            model=settings.embedding_model,
            top_k=top_k,
            min_score=settings.min_similarity_score,
        )
    else:
        search_mode = "keyword"
        results = search_chunks(q, CHUNKS, top_k=top_k)

    if not results:
        return AskResponse(
            question=q,
            found=False,
            mode="no_match",
            search_mode=search_mode,
            answer="В базе знаний не найдено подходящих фрагментов для ответа на этот вопрос.",
            sources=[],
        )

    sources = [
        SourceChunk(
            id=chunk["id"],
            source=chunk["source"],
            score=round(score, 3),
            text=chunk["text"],
        )
        for score, chunk in results
    ]
    matched_chunks = [chunk for _, chunk in results]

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
            search_mode=search_mode,
            answer=answer,
            sources=sources,
        )

    best = sources[0]
    return AskResponse(
        question=q,
        found=True,
        mode="retrieval_only",
        search_mode=search_mode,
        answer=(
            f"LLM пока не настроена (заполни .env). Лучший фрагмент из файла {best.source}:\n\n"
            f"{best.text}"
        ),
        sources=sources,
    )
