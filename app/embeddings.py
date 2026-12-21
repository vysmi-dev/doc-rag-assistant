"""
Получение эмбеддингов (числовых векторов смысла) через OpenAI-совместимый API.

Подходит для Ollama (/v1/embeddings), OpenRouter, OpenAI и локальных шлюзов.
Запросы к localhost идут напрямую в обход системного прокси Windows.
"""

from urllib.parse import urlparse

import httpx

from app.config import Settings

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def get_embeddings(texts: list[str], settings: Settings) -> list[list[float]]:
    """Превращает список текстов в список векторов float через /embeddings."""
    if not texts:
        return []
    if not settings.is_embedding_configured:
        raise RuntimeError(
            "Эмбеддинги не настроены: проверьте LLM_BASE_URL и EMBEDDING_MODEL в файле .env"
        )

    url = f"{settings.llm_base_url}/embeddings"
    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    payload = {
        "model": settings.embedding_model,
        "input": texts,
    }

    hostname = (urlparse(settings.llm_base_url).hostname or "").lower()
    use_system_proxy = hostname not in LOCAL_HOSTS

    with httpx.Client(timeout=settings.llm_timeout_seconds, trust_env=use_system_proxy) as client:
        response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()

    items = sorted(data["data"], key=lambda item: item["index"])
    return [item["embedding"] for item in items]
