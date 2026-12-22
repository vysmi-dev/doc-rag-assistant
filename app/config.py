"""
Чтение настроек проекта из файла .env (который НЕ попадает в Git).
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_timeout_seconds: float
    embedding_model: str
    min_similarity_score: float
    telegram_bot_token: str
    bot_api_url: str

    @property
    def is_llm_configured(self) -> bool:
        """
        LLM считается настроенной, если заданы URL и имя модели.
        Ключ обязателен для облачных API (OpenRouter и др.), но для локальной Ollama
        он может быть пустым или заглушкой (например, 'ollama').
        """
        return bool(self.llm_base_url and self.llm_model)

    @property
    def is_embedding_configured(self) -> bool:
        """Векторный поиск включён, если заданы LLM_BASE_URL и EMBEDDING_MODEL."""
        return bool(self.llm_base_url and self.embedding_model)


def get_settings() -> Settings:
    return Settings(
        llm_base_url=os.getenv("LLM_BASE_URL", "").strip().rstrip("/"),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "").strip(),
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "45")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "").strip(),
        min_similarity_score=float(os.getenv("MIN_SIMILARITY_SCORE", "0.40")),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        bot_api_url=os.getenv("BOT_API_URL", "http://127.0.0.1:8000").strip().rstrip("/"),
    )
