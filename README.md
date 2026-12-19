# doc-rag-assistant

Telegram-бот и FastAPI-сервис, который отвечает на вопросы по загруженным документам (`.md` / `.txt` / `.pdf`) **строго по тексту с указанием источника**.

## Статус проекта
- [x] Каркас репозитория и тестовые документы
- [x] Шаг 1: чтение документов и разбиение на чанки по абзацам (`app/chunker.py`)
- [x] Шаг 2 (прототип): поиск релевантных чанков (`app/retriever.py`)
- [x] Шаг 3: HTTP API на FastAPI (`/health`, `/chunks`, `/ask`)
- [ ] Шаг 4: подключение LLM API и векторной базы (`ChromaDB`)
- [ ] Шаг 5: Telegram-бот на `aiogram 3`
- [ ] Шаг 6: упаковка в Docker и тесты

## Стек (план)
- Python 3.12+
- FastAPI + Pydantic
- ChromaDB (векторная база знаний)
- LLM API (OpenAI-совместимый API: DeepSeek / GigaChat / YandexGPT)
- aiogram 3 (Telegram-бот)
- Docker / docker-compose

## Быстрый старт
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

После запуска открой в браузере:
- `http://127.0.0.1:8000/docs` — интерактивный Swagger UI (можно сразу тестить `/health`, `/chunks` и `/ask`).
