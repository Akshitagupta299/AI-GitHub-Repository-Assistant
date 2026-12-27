from functools import lru_cache
import torch
from sentence_transformers import SentenceTransformer

from app.config.settings import settings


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
        tokenizer_kwargs={"padding_side": "left"},
    )
    model.max_seq_length = 8192
    return model
