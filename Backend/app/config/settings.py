from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    DATABASE_URL: str
    SECRET_KEY: str
    GEMINI_API_KEY: str

    FRONTEND_URL: str = "http://localhost:5173"

    CHROMA_DB_PATH: str = "chroma_db"
    REPOSITORIES_PATH: str = "repositories"

    EMBEDDING_MODEL_NAME: str = "jinaai/jina-code-embeddings-0.5b"
    CODE_CHUNK_MAX_TOKENS: int = 1000
    DOC_CHUNK_MAX_TOKENS: int = 650
    DOC_CHUNK_OVERLAP_TOKENS: int = 100
    UTILITY_CHUNK_MAX_TOKENS: int = 2000
    UTILITY_CHUNK_OVERLAP_TOKENS: int = 100

    RETRIEVAL_LEXICAL_K: int = 5
    RETRIEVAL_SEMANTIC_K: int = 5
    HYBRID_BM25_WEIGHT: float = 0.4
    HYBRID_SEMANTIC_WEIGHT: float = 0.6
    MIN_FILTERED_RESULTS: int = 2
    RERANKER_MODEL_NAME: str = "BAAI/bge-reranker-base"
    RERANK_TOP_N: int = 5

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8"
    )


settings = Settings()