from typing import List
import chromadb
from chromadb.api.models.Collection import Collection

from app.config.settings import settings


client = chromadb.PersistentClient(path=settings.CHROMA_DB_PATH)


def get_or_create_repository_collection(
    repository_name: str,
    reset: bool = False,
) -> Collection:
    """
    Return a ChromaDB collection for `repository_name`.
    When `reset=True`, recreates the collection cleanly to avoid stale
    chunks or embedding dimension mismatches on re-indexing.
    """
    if reset:
        try:
            client.delete_collection(name=repository_name)
        except Exception:
            pass

    return client.get_or_create_collection(name=repository_name)


def get_repository_collection(repository_name: str) -> Collection:
    """Return an existing repository collection."""
    return client.get_collection(name=repository_name)


def store_repository_embeddings(
    collection: Collection,
    embedded_chunks: List[dict],
    batch_size: int = 500,
):
    """Store embedded chunks and metadata in ChromaDB in safe batches."""
    if not embedded_chunks:
        print("No chunks to store in ChromaDB.")
        return

    total = len(embedded_chunks)
    for start in range(0, total, batch_size):
        batch = embedded_chunks[start : start + batch_size]

        ids = [f"{chunk['file_path']}::{chunk['chunk_number']}" for chunk in batch]
        documents = [chunk["chunk"] for chunk in batch]
        embeddings = [chunk["embedding"] for chunk in batch]
        metadatas = [
            {
                "file_path": chunk["file_path"],
                "name": chunk["name"],
                "chunk_type": chunk["chunk_type"],
                "language": chunk.get("language", "unknown"),
                "chunk_number": chunk["chunk_number"],
            }
            for chunk in batch
        ]

        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    print(f"Successfully stored {total} chunks in ChromaDB.")
