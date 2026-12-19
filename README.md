# doc-rag-assistant

Telegram-бот и FastAPI-сервис, который отвечает на вопросы по загруженным документам (`.md` / `.txt` / `.pdf`) **строго по тексту с указанием источника**.

## Статус проекта
- [x] Каркас репозитория и тестовые документы
- [ ] Шаг 1: чтение документов, разбиение на чанки и индексация в локальной векторной БД (MVP)
- [ ] Шаг 2: подключение LLM API и ответы со ссылкой на источник
- [ ] Шаг 3: HTTP API на FastAPI (`/health`, `/ingest`, `/ask`)
- [ ] Шаг 4: Telegram-бот на `aiogram 3`
- [ ] Шаг 5: упаковка в Docker и тесты

## Стек (план)
- Python 3.12+
- FastAPI + Pydantic
- ChromaDB (векторная база знаний)
- LLM API (OpenAI-совместимый API: DeepSeek / GigaChat / YandexGPT)
- aiogram 3 (Telegram-бот)
- Docker / docker-compose

## Быстрый старт (обновится после MVP)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
