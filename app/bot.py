"""
Telegram-бот на aiogram 3 поверх нашего FastAPI-сервиса.

Зачем бот ходит именно в FastAPI (/ask, /health), а не вызывает функции напрямую?
Это разделение ответственности: API остаётся единым ядром (его можно подключить
и к веб-интерфейсу, и к Telegram-боту, и к корпоративному чату).

Запуск:
  1. Убедись, что запущена Ollama (если используешь локальные модели) и FastAPI:
       uvicorn app.main:app --reload
  2. Укажи TELEGRAM_BOT_TOKEN в .env (получить у @BotFather).
  3. Запусти бота:
       python -m app.bot
"""

import asyncio
import logging
from urllib.parse import urlparse

import httpx
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import Message

from app.config import get_settings

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
TELEGRAM_MESSAGE_LIMIT = 4000

logger = logging.getLogger(__name__)


def _use_system_proxy(base_url: str) -> bool:
    """Отключаем системный прокси Windows для обращений к локальному FastAPI."""
    hostname = (urlparse(base_url).hostname or "").lower()
    return hostname not in LOCAL_HOSTS


def format_rag_reply(data: dict) -> str:
    """Форматирует JSON-ответ от GET /ask в аккуратное сообщение для Telegram."""
    answer = str(data.get("answer", "")).strip() or "Пустой ответ от сервиса."
    sources = data.get("sources") or []
    search_mode = data.get("search_mode", "keyword")

    lines = [answer]
    if sources:
        lines.append("")
        lines.append(f"Источники ({search_mode}):")
        seen: set[str] = set()
        for item in sources:
            source_name = str(item.get("source", "unknown"))
            score = item.get("score")
            label = f"{source_name} (score: {score})" if score is not None else source_name
            if label not in seen:
                seen.add(label)
                lines.append(f"• {label}")

    text = "\n".join(lines)
    if len(text) > TELEGRAM_MESSAGE_LIMIT:
        return text[: TELEGRAM_MESSAGE_LIMIT - 3] + "..."
    return text


async def call_api(api_url: str, path: str, params: dict | None = None, timeout: float = 120.0) -> dict:
    """Выполняет асинхронный GET-запрос к нашему FastAPI-сервису."""
    async with httpx.AsyncClient(
        timeout=timeout,
        trust_env=_use_system_proxy(api_url),
    ) as client:
        response = await client.get(f"{api_url}{path}", params=params)
        response.raise_for_status()
        return response.json()


def build_dispatcher(api_url: str, timeout: float = 120.0) -> Dispatcher:
    """Создаёт Dispatcher с командами /start, /help, /status и обработкой вопросов."""
    dp = Dispatcher()

    @dp.message(Command("start", "help"))
    async def cmd_start(message: Message) -> None:
        await message.answer(
            "Привет! Я RAG-ассистент по базе знаний.\n\n"
            "Просто напиши свой вопрос обычным текстом — я найду подходящие фрагменты "
            "в загруженных документах (.md, .txt, .pdf) и отвечу строго по ним.\n\n"
            "Команды:\n"
            "/status — проверить состояние API и моделей\n"
            "/help — показать эту справку"
        )

    @dp.message(Command("status"))
    async def cmd_status(message: Message) -> None:
        try:
            health = await call_api(api_url, "/health", timeout=10.0)
        except httpx.HTTPError as exc:
            await message.answer(f"API недоступен ({api_url}): {exc}")
            return

        llm_info = health.get("llm_model") or "не настроена"
        emb_info = health.get("embedding_model") or "не настроена (поиск по словам)"
        await message.answer(
            "Состояние сервиса:\n"
            f"• Статус: {health.get('status')}\n"
            f"• Чанков загружено: {health.get('chunks_loaded')}\n"
            f"• Векторов в индексе: {health.get('vectors_indexed')}\n"
            f"• LLM: {llm_info}\n"
            f"• Эмбеддинги: {emb_info}"
        )

    @dp.message(F.text)
    async def handle_question(message: Message) -> None:
        question = (message.text or "").strip()
        if len(question) < 3:
            await message.answer("Напиши вопрос чуть подробнее (минимум 3 символа).")
            return

        try:
            data = await call_api(
                api_url,
                "/ask",
                params={"q": question, "top_k": 2},
                timeout=timeout,
            )
        except httpx.HTTPStatusError as exc:
            await message.answer(f"Ошибка сервиса (HTTP {exc.response.status_code}). Попробуй позже.")
            return
        except httpx.HTTPError as exc:
            await message.answer(f"Не удалось связаться с API ({api_url}): {exc}")
            return

        await message.answer(format_rag_reply(data))

    return dp


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    if not settings.telegram_bot_token:
        raise RuntimeError(
            "Не задан TELEGRAM_BOT_TOKEN в .env. Получи токен у @BotFather и добавь его в .env."
        )

    bot = Bot(token=settings.telegram_bot_token)
    dp = build_dispatcher(settings.bot_api_url, timeout=settings.llm_timeout_seconds)
    logger.info("Telegram-бот запущен. API: %s", settings.bot_api_url)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
