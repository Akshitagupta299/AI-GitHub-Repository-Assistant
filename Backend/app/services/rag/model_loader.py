from functools import lru_cache
from typing import List

import torch
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

from app.config.settings import settings


QUERY_PREFIX = (
    "Find the most relevant code snippet or documentation given the following query:\n"
)


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Lazily load and cache a single shared embedding model instance
    (`jinaai/jina-code-embeddings-0.5b` by default).
    """
    model_kwargs = {"trust_remote_code": True}
    if torch.cuda.is_available():
        model_kwargs["torch_dtype"] = torch.bfloat16

    model = SentenceTransformer(
        settings.EMBEDDING_MODEL_NAME,
        trust_remote_code=True,
        model_kwargs=model_kwargs,
        processor_kwargs={"padding_side": "left"},
    )
    model.max_seq_length = 8192
    return model


class JinaCodeEmbeddings(Embeddings):
    """LangChain `Embeddings` adapter around the shared Jina code embedding model."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        model = get_embedding_model()
        vectors = model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> List[float]:
        model = get_embedding_model()
        prefixed_query = f"{QUERY_PREFIX}{text}"
        vector = model.encode(
            prefixed_query,
            normalize_embeddings=True,
        )
        return vector.tolist()


@lru_cache(maxsize=1)
def get_reranker_model() -> HuggingFaceCrossEncoder:
    """Lazily load and cache the cross-encoder reranker model."""
    return HuggingFaceCrossEncoder(model_name=settings.RERANKER_MODEL_NAME)
