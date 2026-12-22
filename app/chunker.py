"""
Шаг 1 для RAG: чтение документов из папки data/ и разбиение текста на чанки.

Зачем это нужно?
Языковая модель (LLM) не может (и не должна) каждый раз читать всю базу знаний целиком.
Поэтому документы режут на небольшие фрагменты (чанки), сохраняют их в базу поиска,
а на вопрос пользователя достают только 2–3 самых подходящих фрагмента.
"""

from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


def extract_pdf_text(file_path: Path) -> str:
    """Извлекает текст из всех страниц PDF-файла."""
    reader = PdfReader(str(file_path))
    if reader.is_encrypted:
        raise ValueError(f"PDF '{file_path.name}' защищён паролем и не может быть прочитан.")
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(page for page in pages if page).strip()


def read_document_text(file_path: Path) -> str:
    """Читает текст из .md, .txt или .pdf файла."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf_text(file_path)
    return file_path.read_text(encoding="utf-8").strip()


def load_documents(data_dir: Path) -> list[dict]:
    """Читает все поддерживаемые файлы (.md, .txt, .pdf) из папки data_dir."""
    documents = []
    if not data_dir.exists():
        return documents
    for file_path in sorted(data_dir.iterdir()):
        if file_path.suffix.lower() in SUPPORTED_EXTENSIONS and file_path.is_file():
            text = read_document_text(file_path)
            if text:
                documents.append(
                    {
                        "source": file_path.name,
                        "text": text,
                    }
                )
    return documents


def split_into_chunks(text: str, chunk_size: int = 350, min_chunk_size: int = 60) -> list[str]:
    """
    Режет текст по абзацам (\\n\\n), не разрывая слова и не оставляя крошечных хвостов.

    Если один абзац сам по себе длиннее chunk_size, он остаётся отдельным чанком,
    чтобы не потерять смысл (на практике его можно дополнительно резать по предложениям).
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for paragraph in paragraphs:
        added_len = len(paragraph) if not current_parts else len(paragraph) + 2
        if current_parts and current_len + added_len > chunk_size:
            chunks.append("\n\n".join(current_parts))
            current_parts = [paragraph]
            current_len = len(paragraph)
        else:
            current_parts.append(paragraph)
            current_len += added_len

    if current_parts:
        last_chunk = "\n\n".join(current_parts)
        if chunks and len(last_chunk) < min_chunk_size:
            chunks[-1] = f"{chunks[-1]}\n\n{last_chunk}"
        else:
            chunks.append(last_chunk)

    return chunks


def build_chunks(data_dir: Path, chunk_size: int = 350, min_chunk_size: int = 60) -> list[dict]:
    """Собирает единый список чанков с указанием источника (имя файла и номер)."""
    all_chunks = []
    for doc in load_documents(data_dir):
        parts = split_into_chunks(
            doc["text"],
            chunk_size=chunk_size,
            min_chunk_size=min_chunk_size,
        )
        for index, part in enumerate(parts, start=1):
            all_chunks.append(
                {
                    "id": f"{doc['source']}::chunk-{index}",
                    "source": doc["source"],
                    "chunk_index": index,
                    "text": part,
                }
            )
    return all_chunks


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    data_folder = project_root / "data"

    chunks = build_chunks(data_folder)
    print(f"Найдено чанков: {len(chunks)}\n")
    for item in chunks:
        preview = item["text"].replace("\n", " ")[:120]
        print(f"[{item['id']}] ({len(item['text'])} симв.) -> {preview}...")
