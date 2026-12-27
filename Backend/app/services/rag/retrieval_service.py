from chromadb.api.models.Collection import Collection

from app.services.rag.model_loader import get_embedding_model


QUERY_PREFIX = "Find the most relevant code snippet or documentation given the following query:\n"


def retrieve_relevant_chunks(
    collection: Collection,
    question: str,
    top_k: int = 8,
):
    """Retrieve the most relevant repository chunks for the user's question."""
    model = get_embedding_model()
    prefixed_query = f"{QUERY_PREFIX}{question}"

    question_embedding = model.encode(
        prefixed_query,
        normalize_embeddings=True,
    ).tolist()

    return collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
