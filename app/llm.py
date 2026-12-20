"""
Шаг 4 для RAG: генерация ответа через любой OpenAI-совместимый LLM API.

Работает без тяжёлых SDK — обычный HTTP POST-запрос на /chat/completions через httpx.
Подходит для:
  - OpenRouter (бесплатные модели с суффиксом :free)
  - Ollama (локальный запуск на своём ПК, http://localhost:11434/v1)
  - DeepSeek и любых российских OpenAI-совместимых шлюзов
"""

import httpx

from app.config import Settings

SYSTEM_PROMPT = (
    "Ты технический ассистент поддержки. Отвечай на вопрос пользователя "
    "СТРОГО на основе переданных фрагментов документации.\n"
    "Правила:\n"
    "1. Если в фрагментах нет прямого ответа, честно скажи, что в базе знаний нет информации.\n"
    "2. Ничего не выдумывай от себя.\n"
    "3. В конце кратко укажи файл-источник (например: Источник: network_checklist.md)."
)


def build_user_prompt(question: str, chunks: list[dict]) -> str:
    """Собирает контекст из найденных чанков и сам вопрос пользователя."""
    context_blocks = [
        f"[{item['id']}] (файл: {item['source']})\n{item['text']}"
        for item in chunks
    ]
    context_text = "\n\n---\n\n".join(context_blocks)
    return f"Фрагменты документации:\n\n{context_text}\n\nВопрос пользователя: {question}"


def generate_rag_answer(question: str, chunks: list[dict], settings: Settings) -> str:
    """Отправляет найденные чанки и вопрос в LLM API и возвращает текст ответа."""
    if not settings.is_llm_configured:
        raise RuntimeError("LLM не настроена: проверьте LLM_BASE_URL и LLM_MODEL в файле .env")

    url = f"{settings.llm_base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    payload = {
        "model": settings.llm_model,
        "temperature": 0.1,  # Низкая температура = меньше фантазий и строже опора на текст
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, chunks)},
        ],
    }

    with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
        response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()

    return data["choices"][0]["message"]["content"].strip()
