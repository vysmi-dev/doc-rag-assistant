"""
Автотесты для основных модулей doc-rag-assistant:
- chunker (нарезка по абзацам без обрывков)
- retriever (поиск релевантных чанков и честный отказ)
- FastAPI (/health и /ask в режимах no_match, retrieval_only и llm с моком)
"""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.chunker import split_into_chunks
from app.main import app
from app.retriever import search_chunks

client = TestClient(app)


def test_split_into_chunks_keeps_paragraphs_and_merges_short_tail():
    text = (
        "## Раздел 1\n" + "А" * 180 + "\n\n"
        "## Раздел 2\n" + "Б" * 180 + "\n\n"
        "Короткий хвост."
    )
    chunks = split_into_chunks(text, chunk_size=250, min_chunk_size=60)
    assert len(chunks) == 2
    assert "Короткий хвост." in chunks[-1]


def test_search_chunks_finds_relevant_and_rejects_unrelated():
    sample_chunks = [
        {"id": "net::1", "source": "net.md", "text": "Проверка DNS и команды nslookup при сбое сайтов."},
        {"id": "faq::1", "source": "faq.md", "text": "Как оформить баг-репорт: время, шаги и лог ошибки."},
    ]

    found = search_chunks("Не работают сайты, проверить dns", sample_chunks, top_k=1)
    assert len(found) == 1
    assert found[0][1]["id"] == "net::1"

    missing = search_chunks("Сколько стоит подписка на тариф", sample_chunks, top_k=1)
    assert missing == []


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["chunks_loaded"] >= 1


def test_ask_no_match_does_not_call_llm():
    response = client.get("/ask", params={"q": "сколько стоит тариф pro"})
    assert response.status_code == 200
    data = response.json()
    assert data["found"] is False
    assert data["mode"] == "no_match"
    assert data["sources"] == []


def test_ask_retrieval_only_when_llm_unconfigured():
    env_empty = {"LLM_BASE_URL": "", "LLM_API_KEY": "", "LLM_MODEL": ""}
    with patch.dict("os.environ", env_empty, clear=False):
        response = client.get("/ask", params={"q": "как оформить баг-репорт"})
    assert response.status_code == 200
    data = response.json()
    assert data["found"] is True
    assert data["mode"] == "retrieval_only"
    assert data["sources"][0]["id"] == "support_faq.md::chunk-2"


def test_ask_llm_mode_with_mocked_provider():
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "Укажите время, шаги, результат и лог. Источник: support_faq.md"
                }
            }
        ]
    }
    mock_resp.raise_for_status.return_value = None

    env_llm = {
        "LLM_BASE_URL": "http://localhost:11434/v1",
        "LLM_API_KEY": "ollama",
        "LLM_MODEL": "qwen2.5:3b",
    }
    with (
        patch.dict("os.environ", env_llm, clear=False),
        patch("app.llm.httpx.Client.post", return_value=mock_resp) as mock_post,
    ):
        response = client.get("/ask", params={"q": "как оформить баг-репорт"})

    assert response.status_code == 200
    data = response.json()
    assert data["found"] is True
    assert data["mode"] == "llm"
    assert "support_faq.md" in data["answer"]
    assert mock_post.call_args.args[0] == "http://localhost:11434/v1/chat/completions"
    assert mock_post.call_args.kwargs["json"]["temperature"] == 0.1
