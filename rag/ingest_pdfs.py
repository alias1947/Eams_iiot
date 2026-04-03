"""
Task 4: Ingest PDF manuals into ChromaDB with sentence-transformer embeddings.

Default embedding model is configurable (EAMS_NOMIC_MODEL); Nomic-compatible models
often need trust_remote_code=True on first download.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from config.settings import Settings


def _chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    parts: list[str] = []
    for page in reader.pages:
        t = page.extract_text() or ""
        parts.append(t)
    return "\n".join(parts)


def ingest_manuals_folder(
    settings: Settings | None = None,
    reset: bool = False,
) -> int:
    settings = settings or Settings()
    settings.manuals_path.mkdir(parents=True, exist_ok=True)
    settings.chroma_path.mkdir(parents=True, exist_ok=True)

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=settings.nomic_model,
        trust_remote_code=True,
    )
    client = chromadb.PersistentClient(path=str(settings.chroma_path))
    if reset:
        try:
            client.delete_collection(settings.rag_collection)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=settings.rag_collection,
        embedding_function=ef,
        metadata={"description": "EAMS-Lite maintenance manuals"},
    )

    pdfs = list(settings.manuals_path.glob("*.pdf"))
    if not pdfs:
        return 0

    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict] = []
    for pdf in pdfs:
        body = _read_pdf(pdf)
        for i, chunk in enumerate(_chunk_text(body)):
            cid = hashlib.sha256(f"{pdf.name}:{i}:{chunk[:80]}".encode()).hexdigest()[:32]
            ids.append(cid)
            docs.append(chunk)
            metas.append({"source": pdf.name, "chunk": i})

    if not ids:
        return 0
    collection.upsert(ids=ids, documents=docs, metadatas=metas)
    return len(ids)


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest PDFs from data/manuals into ChromaDB")
    p.add_argument("--reset", action="store_true")
    args = p.parse_args()
    n = ingest_manuals_folder(reset=args.reset)
    print(f"Ingested {n} chunks.")


if __name__ == "__main__":
    main()
