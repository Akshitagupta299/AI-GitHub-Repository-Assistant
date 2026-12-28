from typing import List

import chromadb
from chromadb.api.models.Collection import Collection
from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config.settings import settings
from app.services.rag.model_loader import JinaCodeEmbeddings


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


def get_langchain_vectorstore(repository_name: str) -> Chroma:
    """
    Return a LangChain `Chroma` vector store bound to an existing
    repository collection using `JinaCodeEmbeddings`.
    """
    # Ensure the collection already exists before wrapping it
    client.get_collection(name=repository_name)
    return Chroma(
        collection_name=repository_name,
        embedding_function=JinaCodeEmbeddings(),
        client=client,
        create_collection_if_not_exists=False,
    )


def load_collection_documents(collection: Collection) -> List[Document]:
    """
    Load all stored chunks and metadata from a ChromaDB collection as
    LangChain `Document` objects for lexical (`BM25Retriever`) indexing.
    """
    data = collection.get(include=["documents", "metadatas"])
    raw_docs = data.get("documents") or []
    raw_metas = data.get("metadatas") or []

    documents: List[Document] = []
    for index, content in enumerate(raw_docs):
        if not content:
            continue
        metadata = (
            dict(raw_metas[index])
            if index < len(raw_metas) and raw_metas[index]
            else {}
        )
        documents.append(Document(page_content=content, metadata=metadata))

    return documents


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
