# doc-rag-assistant

Telegram-бот и FastAPI-сервис, который отвечает на вопросы по загруженным документам (`.md` / `.txt` / `.pdf`) **строго по тексту с указанием источника**.

## Статус проекта
- [x] Каркас репозитория и тестовые документы
- [x] Шаг 1: чтение документов и разбиение на чанки по абзацам (`app/chunker.py`)
- [x] Шаг 2 (прототип): поиск релевантных чанков (`app/retriever.py`)
- [x] Шаг 3: HTTP API на FastAPI (`/health`, `/chunks`, `/ask`)
- [x] Шаг 4 (часть 1): OpenAI-совместимый клиент LLM (`app/llm.py`, `app/config.py`) и автотесты `pytest` (`tests/test_rag.py`)
- [x] Шаг 4 (часть 2): живой тест с локальной Ollama (`qwen2.5:3b`, 100% GPU) — ответы со ссылкой на источник за ~1с
- [x] Шаг 4 (часть 3): семантический векторный поиск (`qwen3-embedding:0.6b` + `SQLiteVectorStore` + косинусное сходство + `POST /reindex`)
- [ ] Шаг 5: Telegram-бот на `aiogram 3`
- [ ] Шаг 6: упаковка в Docker

## Стек (план)
- Python 3.12+
- FastAPI + Pydantic
- SQLite + косинусное сходство (векторный индекс; интерфейс легко заменить на ChromaDB / Qdrant / pgvector)
- LLM и Embeddings API (OpenAI-совместимый API: Ollama `qwen2.5:3b` + `qwen3-embedding:0.6b`)
- aiogram 3 (Telegram-бот)
- pytest (автотесты)
- Docker / docker-compose

## Быстрый старт
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Запуск автотестов
```powershell
pip install -r requirements-dev.txt
pytest -v
```

После запуска открой в браузере:
- `http://127.0.0.1:8000/docs` — интерактивный Swagger UI (можно сразу тестить `/health`, `/chunks` и `/ask`).
