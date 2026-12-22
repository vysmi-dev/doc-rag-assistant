# doc-rag-assistant

Локальный RAG-сервис на FastAPI, который отвечает на вопросы по загруженным документам (`.md` / `.txt`) **строго по тексту с указанием источника**. Работает полностью локально на GPU через Ollama (либо с любым OpenAI-совместимым API).

## Архитектура

```mermaid
flowchart LR
    U["Пользователь / Swagger / Bot"] --> API["FastAPI (/ask, /upload, /reindex)"]
    API --> EMB["Embeddings API (qwen3-embedding:0.6b)"]
    API --> VS["SQLiteVectorStore (cosine similarity)"]
    EMB --> VS
    API --> KW["Fallback: keyword retriever"]
    VS --> LLM["LLM API (qwen2.5:3b, temp=0.1)"]
    KW --> LLM
    LLM --> OUT["Ответ + ссылка на источник"]
```

## Статус проекта
- [x] Каркас репозитория и тестовые документы (`data/`)
- [x] Разбиение на чанки по абзацам без обрывков (`app/chunker.py`)
- [x] Fallback-поиск по ключевым словам (`app/retriever.py`)
- [x] HTTP API на FastAPI (`/health`, `/chunks`, `/ask`, `/upload`, `/reindex`)
- [x] OpenAI-совместимый клиент LLM с обходом системного прокси для `localhost` (`app/llm.py`)
- [x] Семантический векторный поиск (`qwen3-embedding:0.6b` + `SQLiteVectorStore`)
- [x] Безопасная загрузка `.md` / `.txt` с защитой от `path traversal` и лимитом 2 МБ (`POST /upload`)
- [x] Автотесты `pytest` (`tests/test_rag.py`)
- [ ] Telegram-бот на `aiogram 3`
- [ ] Поддержка PDF и упаковка в Docker

## Стек
- Python 3.12+
- FastAPI + Pydantic + `httpx`
- SQLite + косинусное сходство *(интерфейс хранилища отделён — легко заменить на ChromaDB / Qdrant / pgvector)*
- Ollama: `qwen2.5:3b` (генерация) + `qwen3-embedding:0.6b` (мультиязычные/русские эмбеддинги)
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

## Быстрый старт

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Скопируй .env.example в .env и заполни настройки (например, для Ollama)
Copy-Item .env.example .env

# Запуск API
uvicorn app.main:app --reload
```

После запуска открой `http://127.0.0.1:8000/docs` — там доступны все эндпоинты (`/health`, `/chunks`, `/upload`, `/reindex`, `/ask`).

## Запуск автотестов

```powershell
pip install -r requirements-dev.txt
pytest -v
```
