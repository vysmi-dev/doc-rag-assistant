# doc-rag-assistant

Локальный RAG-сервис на FastAPI и Telegram-бот (`aiogram 3`), которые отвечают на вопросы по загруженным документам (`.md` / `.txt` / `.pdf`) **строго по тексту с указанием источника**. Работает полностью локально на GPU через Ollama (либо с любым OpenAI-совместимым API).

## Архитектура

```mermaid
flowchart LR
    U["Пользователь (Swagger / Telegram-бот)"] --> BOT["aiogram 3 (app/bot.py)"]
    U --> API["FastAPI (/ask, /upload, /reindex)"]
    BOT --> API
    API --> CH["Chunker (.md / .txt / .pdf)"]
    CH --> EMB["Embeddings API (qwen3-embedding:0.6b)"]
    EMB --> VS["SQLiteVectorStore (cosine similarity)"]
    API --> KW["Fallback: keyword retriever"]
    VS --> LLM["LLM API (qwen2.5:3b, temp=0.1)"]
    KW --> LLM
    LLM --> OUT["Ответ + ссылка на источник"]
```

## Что реализовано
- [x] Каркас репозитория и тестовые документы (`data/`)
- [x] Разбиение на чанки по абзацам без обрывков (`app/chunker.py`) + поддержка **PDF** (`pypdf`)
- [x] Fallback-поиск по ключевым словам (`app/retriever.py`)
- [x] HTTP API на FastAPI (`/health`, `/chunks`, `/ask`, `/upload`, `/reindex`)
- [x] OpenAI-совместимый клиент LLM с обходом системного прокси для `localhost` (`app/llm.py`)
- [x] Семантический векторный поиск (`qwen3-embedding:0.6b` + `SQLiteVectorStore`)
- [x] Безопасная загрузка `.md` / `.txt` / `.pdf` с защитой от `path traversal`, проверкой PDF-заголовка и лимитом 5 МБ (`POST /upload`)
- [x] Асинхронный **Telegram-бот** на `aiogram 3` (`app/bot.py`: `/start`, `/help`, `/status`, ответы с источниками)
- [x] Конфигурация **Docker** (`Dockerfile`, `docker-compose.yml`, `.dockerignore`, запуск от non-root пользователя и healthcheck)
- [x] Автотесты `pytest` (`tests/test_rag.py`)

## Стек
- Python 3.12+
- FastAPI + Pydantic + `httpx` + `pypdf`
- `aiogram 3` (Telegram-бот)
- SQLite + косинусное сходство *(интерфейс хранилища отделён — легко заменить на ChromaDB / Qdrant / pgvector)*
- Ollama: `qwen2.5:3b` (генерация) + `qwen3-embedding:0.6b` (мультиязычные/русские эмбеддинги)
- Docker / docker-compose *(не собирался локально на текущем ПК без Docker Desktop)*
- `pytest` (автотесты)

## Реальные замеры косинусного сходства (калибровка порога)

На тестовой базе из 7 чанков и модели `qwen3-embedding:0.6b`:

| Перефразированный вопрос | Найденный раздел | Cosine score |
| :--- | :--- | :---: |
| *«как написать описание ошибки программистам»* | `support_faq.md` (баг-репорт) | **0.572** |
| *«интернет не грузит веб-страницы, хотя пинг проходит»* | `network_checklist.md` (DNS) | **0.511** |
| *«сотрудник забыл вход в личный кабинет»* | `support_faq.md` (доступ) | **0.449** |
| *«сколько стоит пицца маргарита?»* | отсечено по порогу | **0.168** |
| *«какая завтра погода в москве?»* | отсечено по порогу | **0.157** |

По результатам замеров порог `MIN_SIMILARITY_SCORE` снижен с черновых `0.45` до **`0.40`**: все целевые вопросы проходят, нерелевантный шум отсекается без вызова LLM.

## Быстрый старт (локально)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Скопируй .env.example в .env и заполни настройки (например, для Ollama)
Copy-Item .env.example .env

# 1. Запуск FastAPI (Swagger UI: http://127.0.0.1:8000/docs)
uvicorn app.main:app --reload

# 2. (Опционально) Запуск Telegram-бота в отдельном окне терминала
# Сначала добавь TELEGRAM_BOT_TOKEN от @BotFather в .env
python -m app.bot
```

## Запуск через Docker

```powershell
# Только API:
docker compose up --build

# API + Telegram-бот (если задан TELEGRAM_BOT_TOKEN в .env):
docker compose --profile bot up --build
```

## Запуск автотестов

```powershell
pip install -r requirements-dev.txt
pytest -v
```
