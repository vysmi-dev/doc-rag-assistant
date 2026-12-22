"""
Автотесты для основных модулей doc-rag-assistant:
- chunker (нарезка по абзацам без обрывков)
- retriever (поиск по словам и честный отказ)
- vector_store (косинусное сходство и локальный индекс SQLite)
- FastAPI (/health и /ask в режимах no_match, retrieval_only, llm и vector с моками)
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.bot import format_rag_reply
from app.chunker import split_into_chunks
from app.main import app
from app.retriever import search_chunks
from app.vector_store import SQLiteVectorStore, cosine_similarity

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


def test_cosine_similarity_basic_cases():
    assert round(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 5) == 1.0
    assert round(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 5) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_sqlite_vector_store_replaces_and_filters_by_threshold(tmp_path: Path):
    store = SQLiteVectorStore(tmp_path / "vectors.db")
    chunks = [
        {"id": "net::1", "source": "net.md", "chunk_index": 1, "text": "DNS"},
        {"id": "faq::1", "source": "faq.md", "chunk_index": 1, "text": "Bug report"},
    ]
    store.replace_all(chunks, [[1.0, 0.0], [0.0, 1.0]], model="test-embed")
    assert store.count(model="test-embed") == 2

    hits = store.search([0.9, 0.1], model="test-embed", top_k=2, min_score=0.5)
    assert len(hits) == 1
    assert hits[0][1]["id"] == "net::1"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["chunks_loaded"] >= 1


def test_ask_no_match_in_keyword_mode():
    env_keyword = {"LLM_BASE_URL": "", "LLM_API_KEY": "", "LLM_MODEL": "", "EMBEDDING_MODEL": ""}
    with patch.dict("os.environ", env_keyword, clear=False):
        response = client.get("/ask", params={"q": "сколько стоит тариф pro"})
    assert response.status_code == 200
    data = response.json()
    assert data["found"] is False
    assert data["mode"] == "no_match"
    assert data["search_mode"] == "keyword"
    assert data["sources"] == []


def test_ask_retrieval_only_when_llm_unconfigured():
    env_empty = {"LLM_BASE_URL": "", "LLM_API_KEY": "", "LLM_MODEL": "", "EMBEDDING_MODEL": ""}
    with patch.dict("os.environ", env_empty, clear=False):
        response = client.get("/ask", params={"q": "как оформить баг-репорт"})
    assert response.status_code == 200
    data = response.json()
    assert data["found"] is True
    assert data["mode"] == "retrieval_only"
    assert data["search_mode"] == "keyword"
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
        "EMBEDDING_MODEL": "",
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
    assert data["search_mode"] == "keyword"
    assert "support_faq.md" in data["answer"]
    assert mock_post.call_args.args[0] == "http://localhost:11434/v1/chat/completions"
    assert mock_post.call_args.kwargs["json"]["temperature"] == 0.1


def test_ask_vector_mode_uses_embeddings_and_returns_semantic_match(tmp_path: Path):
    test_store = SQLiteVectorStore(tmp_path / "vec.db")
    env_vec = {
        "LLM_BASE_URL": "http://localhost:11434/v1",
        "LLM_API_KEY": "ollama",
        "LLM_MODEL": "",
        "EMBEDDING_MODEL": "test-embed",
        "MIN_SIMILARITY_SCORE": "0.5",
    }

    def fake_embeddings(texts, settings):
        return [[1.0, 0.0] if "DNS" in t or "инет" in t else [0.0, 1.0] for t in texts]

    with (
        patch.dict("os.environ", env_vec, clear=False),
        patch("app.main.VECTOR_STORE", test_store),
        patch("app.main.get_embeddings", side_effect=fake_embeddings),
    ):
        response = client.get("/ask", params={"q": "инет не грузит", "top_k": 1})

    assert response.status_code == 200
    data = response.json()
    assert data["found"] is True
    assert data["search_mode"] == "vector"
    assert data["sources"][0]["source"] == "network_checklist.md"


def test_upload_rejects_unsupported_extension():
    response = client.post(
        "/upload",
        files={"file": ("script.exe", b"binary", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert ".md, .txt и .pdf" in response.json()["detail"]


def test_upload_rejects_fake_pdf_header(tmp_path: Path):
    with patch("app.main.DATA_DIR", tmp_path):
        response = client.post(
            "/upload",
            files={"file": ("fake.pdf", b"not a real pdf", "application/pdf")},
        )
    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


def test_upload_valid_pdf_with_mocked_reader(tmp_path: Path):
    env_keyword = {"LLM_BASE_URL": "", "LLM_API_KEY": "", "LLM_MODEL": "", "EMBEDDING_MODEL": ""}
    with (
        patch.dict("os.environ", env_keyword, clear=False),
        patch("app.main.DATA_DIR", tmp_path),
        patch("app.main.extract_pdf_text", return_value="Инструкция из PDF-документа."),
        patch("app.chunker.extract_pdf_text", return_value="Инструкция из PDF-документа."),
    ):
        response = client.post(
            "/upload",
            files={"file": ("manual.pdf", b"%PDF-1.4\n%fake-body", "application/pdf")},
        )
    assert response.status_code == 200
    assert response.json()["filename"] == "manual.pdf"
    assert (tmp_path / "manual.pdf").exists()


def test_format_rag_reply_includes_sources_and_truncates():
    reply = format_rag_reply(
        {
            "answer": "Проверьте DNS.",
            "search_mode": "vector",
            "sources": [
                {"source": "network_checklist.md", "score": 0.511},
                {"source": "network_checklist.md", "score": 0.511},
            ],
        }
    )
    assert "Проверьте DNS." in reply
    assert "Источники (vector):" in reply
    assert reply.count("network_checklist.md (score: 0.511)") == 1

    long_reply = format_rag_reply({"answer": "А" * 5000, "sources": []})
    assert len(long_reply) == 4000
    assert long_reply.endswith("...")


def test_upload_saves_markdown_and_blocks_path_traversal(tmp_path: Path):
    env_keyword = {"LLM_BASE_URL": "", "LLM_API_KEY": "", "LLM_MODEL": "", "EMBEDDING_MODEL": ""}
    with (
        patch.dict("os.environ", env_keyword, clear=False),
        patch("app.main.DATA_DIR", tmp_path),
    ):
        response = client.post(
            "/upload",
            files={"file": ("../../evil_note.md", "# Тест\n\nНовый документ для базы.".encode("utf-8"), "text/markdown")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == "evil_note.md"
    assert (tmp_path / "evil_note.md").exists()
    assert not (tmp_path.parent.parent / "evil_note.md").exists()
