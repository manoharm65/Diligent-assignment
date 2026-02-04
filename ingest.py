from __future__ import annotations

import argparse
import hashlib
from typing import Any

from tqdm import tqdm

from src.jarvis.chunking import chunk_text
from src.jarvis.config import get_settings
from src.jarvis.embeddings import embed_texts, embedding_dimension
from src.jarvis.loader import load_documents
from src.jarvis.pinecone_store import PineconeStore


def _stable_id(source: str, chunk_index: int, text: str) -> str:
    h = hashlib.sha1()
    h.update(source.encode("utf-8"))
    h.update(f":{chunk_index}:".encode("utf-8"))
    h.update(text.encode("utf-8", errors="ignore"))
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest enterprise knowledge into Pinecone")
    parser.add_argument("--data_dir", default="data", help="Directory with .txt/.md/.pdf")
    args = parser.parse_args()

    settings = get_settings()

    docs = load_documents(args.data_dir)
    if not docs:
        print("No documents found to ingest.")
        return

    dim = embedding_dimension(settings.embedding_model)
    store = PineconeStore(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index_name,
        cloud=settings.pinecone_cloud,
        region=settings.pinecone_region,
        dimension=dim,
        namespace=settings.pinecone_namespace,
    )

    vectors: list[tuple[str, list[float], dict[str, Any]]] = []
    for d in docs:
        chunks = chunk_text(d.text, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            continue

        texts = [c.text for c in chunks]
        embs = embed_texts(settings.embedding_model, texts)

        for c, v in zip(chunks, embs):
            vec_id = _stable_id(d.path, c.chunk_index, c.text)
            metadata = {
                "source": d.path,
                "chunk_index": c.chunk_index,
                # Store text for retrieval + citations
                "text": c.text,
            }
            vectors.append((vec_id, v, metadata))

    if not vectors:
        print("No chunks produced; nothing to upsert.")
        return

    print(
        f"Upserting {len(vectors)} chunks to index '{settings.pinecone_index_name}' "
        f"(namespace='{settings.pinecone_namespace}')..."
    )

    # Upsert in batches with progress
    batch_size = 100
    for i in tqdm(range(0, len(vectors), batch_size)):
        store.upsert(vectors[i : i + batch_size], batch_size=batch_size)

    print("Ingestion complete.")


if __name__ == "__main__":
    main()
