from typing import List

from app.services.rag.model_loader import get_embedding_model


CODE_PASSAGE_PREFIX = "Candidate code snippet:\n"
DOC_PASSAGE_PREFIX = "Documentation or configuration:\n"
CODE_CHUNK_TYPES = {"module", "function", "class", "method", "code"}


def format_chunk_for_embedding(chunk: dict) -> str:
    """
    Format a chunk with asymmetric task prefix and file/symbol context
    for `jina-code-embeddings-0.5b`.
    """
    chunk_type = chunk.get("chunk_type", "code")
    prefix = CODE_PASSAGE_PREFIX if chunk_type in CODE_CHUNK_TYPES else DOC_PASSAGE_PREFIX

    return (
        f"{prefix}"
        f"File: {chunk['file_path']}\n"
        f"Type: {chunk_type} | Name: {chunk['name']}\n\n"
        f"{chunk['chunk']}"
    )


def generate_embeddings(chunk_data: List[dict], batch_size: int = 16) -> List[dict]:
    """Generate normalized dense embeddings for all repository chunks."""
    if not chunk_data:
        return []

    model = get_embedding_model()
    formatted_texts = [format_chunk_for_embedding(chunk) for chunk in chunk_data]

    vectors = model.encode(
        formatted_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    embedded_chunks: List[dict] = []
    for chunk, vector in zip(chunk_data, vectors):
        enriched = dict(chunk)
        enriched["embedding"] = vector.tolist()
        embedded_chunks.append(enriched)

    return embedded_chunks
