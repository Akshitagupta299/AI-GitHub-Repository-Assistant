import os
import re
from typing import Any, Dict, List, Optional

from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    EnsembleRetriever,
)
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from app.config.settings import settings
from app.services.rag.model_loader import get_reranker_model
from app.services.rag.vector_database import (
    get_langchain_vectorstore,
    get_repository_collection,
    load_collection_documents,
)


DOC_INTENT_KEYWORDS = {
    "readme",
    "setup",
    "install",
    "installation",
    "architecture",
    "license",
    "documentation",
    "overview",
}

UTILITY_INTENT_KEYWORDS = {
    "dockerfile",
    "docker",
    "dependencies",
    "dependency",
    "requirements",
    "env",
    "makefile",
    "config",
    "configuration",
}

LANGUAGE_ALIASES: Dict[str, str] = {
    "python": "python",
    "py": "python",
    "java": "java",
    "javascript": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
    "tsx": "tsx",
    "react": "tsx",
    "jsx": "tsx",
    "cpp": "cpp",
    "c++": "cpp",
    "php": "php",
    "html": "html",
    "css": "css",
    "go": "go",
    "golang": "go",
    "rust": "rust",
    "markdown": "markdown",
    "yaml": "yaml",
    "yml": "yaml",
    "json": "json",
    "dockerfile": "dockerfile",
}


def code_tokenize(text: str) -> List[str]:
    """
    Code-aware tokenizer for BM25 lexical matching.
    Preserves compound identifiers (e.g., `create_access_token`) while also
    splitting on snake_case, camelCase/PascalCase, and path punctuation.
    """
    if not text:
        return []

    raw_tokens = re.findall(r"[A-Za-z0-9_]+", text)
    tokens: List[str] = []

    for token in raw_tokens:
        lower_full = token.lower()
        tokens.append(lower_full)

        # Split snake_case and camelCase boundaries
        for snake_part in token.split("_"):
            if not snake_part:
                continue
            camel_parts = re.sub(
                r"([a-z0-9])([A-Z])", r"\1 \2", snake_part
            ).split()
            for part in camel_parts:
                lower_part = part.lower()
                if lower_part != lower_full:
                    tokens.append(lower_part)

    return tokens


def matches_metadata_filter(
    metadata: Dict[str, Any],
    chroma_filter: Optional[Dict[str, Any]],
) -> bool:
    """Evaluate a Chroma-style metadata filter dict against a chunk's metadata."""
    if not chroma_filter:
        return True

    if "$and" in chroma_filter:
        return all(
            matches_metadata_filter(metadata, clause)
            for clause in chroma_filter["$and"]
        )

    if "$or" in chroma_filter:
        return any(
            matches_metadata_filter(metadata, clause)
            for clause in chroma_filter["$or"]
        )

    for field, condition in chroma_filter.items():
        value = metadata.get(field)
        if isinstance(condition, dict):
            if "$in" in condition and value not in condition["$in"]:
                return False
            if "$eq" in condition and value != condition["$eq"]:
                return False
        elif value != condition:
            return False

    return True


def infer_metadata_filter(
    question: str,
    available_metadatas: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Infer a metadata filter from the user's question to narrow the search space
    by `file_path`, `language`, or `chunk_type`.
    """
    if not question or not available_metadatas:
        return None

    q_lower = question.lower()
    q_words = set(re.findall(r"[a-z0-9_+.\-]+", q_lower))
    conditions: List[Dict[str, Any]] = []

    # 1. Explicit file path / filename mention
    all_paths = sorted({m.get("file_path", "") for m in available_metadatas if m.get("file_path")})
    matched_paths: List[str] = []
    for path in all_paths:
        path_lower = path.lower()
        base_lower = os.path.basename(path_lower)
        if path_lower in q_lower or (
            len(base_lower) >= 3
            and re.search(rf"(?<![a-z0-9_./\-]){re.escape(base_lower)}(?![a-z0-9_./\-])", q_lower)
        ):
            matched_paths.append(path)

    if matched_paths:
        if len(matched_paths) == 1:
            conditions.append({"file_path": matched_paths[0]})
        else:
            conditions.append({"file_path": {"$in": matched_paths}})

    # 2. Explicit language mention (only if present in repository)
    available_languages = {m.get("language") for m in available_metadatas if m.get("language")}
    detected_languages = {
        LANGUAGE_ALIASES[word]
        for word in q_words
        if word in LANGUAGE_ALIASES and LANGUAGE_ALIASES[word] in available_languages
    }
    if len(detected_languages) == 1 and not matched_paths:
        conditions.append({"language": next(iter(detected_languages))})

    # 3. Chunk-type intent (doc vs utility) when no specific code file/language was named
    available_types = {m.get("chunk_type") for m in available_metadatas if m.get("chunk_type")}
    if not matched_paths and not detected_languages:
        has_doc_intent = bool(q_words & DOC_INTENT_KEYWORDS)
        has_utility_intent = bool(q_words & UTILITY_INTENT_KEYWORDS)

        if has_doc_intent and not has_utility_intent and "documentation" in available_types:
            conditions.append({"chunk_type": "documentation"})
        elif has_utility_intent and not has_doc_intent and "utility" in available_types:
            conditions.append({"chunk_type": "utility"})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


class TopKCandidateRetriever(BaseRetriever):
    """
    Wraps a LangChain `EnsembleRetriever` to cap the candidate pool before
    reranking (e.g., top 5 fused chunks) and perform safe unfiltered fallback.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    filtered_retriever: Optional[BaseRetriever] = None
    unfiltered_retriever: BaseRetriever
    candidate_k: int = 5
    min_filtered_results: int = 2

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        if self.filtered_retriever is not None:
            docs = self.filtered_retriever.invoke(query)
            if len(docs) >= self.min_filtered_results:
                return docs[: self.candidate_k]

        docs = self.unfiltered_retriever.invoke(query)
        return docs[: self.candidate_k]


def _build_hybrid_ensemble(
    *,
    documents: List[Document],
    vectorstore: Any,
    metadata_filter: Optional[Dict[str, Any]],
    lexical_k: int,
    semantic_k: int,
    bm25_weight: float,
    semantic_weight: float,
) -> Optional[EnsembleRetriever]:
    filtered_docs = [
        doc
        for doc in documents
        if matches_metadata_filter(doc.metadata, metadata_filter)
    ]
    if not filtered_docs:
        return None

    bm25_retriever = BM25Retriever.from_documents(
        filtered_docs,
        preprocess_func=code_tokenize,
    )
    bm25_retriever.k = min(lexical_k, len(filtered_docs))

    search_kwargs: Dict[str, Any] = {"k": semantic_k}
    if metadata_filter:
        search_kwargs["filter"] = metadata_filter

    semantic_retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

    return EnsembleRetriever(
        retrievers=[bm25_retriever, semantic_retriever],
        weights=[bm25_weight, semantic_weight],
    )


def retrieve_relevant_chunks(
    *,
    repository_name: str,
    question: str,
    top_k: int | None = None,
    documents: Optional[List[Document]] = None,
    vectorstore: Any = None,
    reranker_model: Any = None,
    use_reranker: bool = True,
) -> List[Document]:
    """
    Retrieve relevant repository chunks using:
    1. Metadata filter inference (`file_path`, `language`, `chunk_type`)
    2. Hybrid retrieval (`BM25Retriever` + `Chroma` via `EnsembleRetriever`)
    3. Cross-encoder reranking (`ContextualCompressionRetriever` + `CrossEncoderReranker`)
    """
    if documents is None or vectorstore is None:
        collection = get_repository_collection(repository_name)
        if documents is None:
            documents = load_collection_documents(collection)
        if vectorstore is None:
            vectorstore = get_langchain_vectorstore(repository_name)

    if not documents:
        return []

    lexical_k = settings.RETRIEVAL_LEXICAL_K
    semantic_k = settings.RETRIEVAL_SEMANTIC_K
    candidate_k = top_k or max(lexical_k, semantic_k)
    rerank_top_n = min(settings.RERANK_TOP_N, candidate_k)

    available_metadatas = [doc.metadata for doc in documents]
    metadata_filter = infer_metadata_filter(question, available_metadatas)

    unfiltered_ensemble = _build_hybrid_ensemble(
        documents=documents,
        vectorstore=vectorstore,
        metadata_filter=None,
        lexical_k=lexical_k,
        semantic_k=semantic_k,
        bm25_weight=settings.HYBRID_BM25_WEIGHT,
        semantic_weight=settings.HYBRID_SEMANTIC_WEIGHT,
    )
    if unfiltered_ensemble is None:
        return []

    filtered_ensemble = None
    if metadata_filter is not None:
        filtered_ensemble = _build_hybrid_ensemble(
            documents=documents,
            vectorstore=vectorstore,
            metadata_filter=metadata_filter,
            lexical_k=lexical_k,
            semantic_k=semantic_k,
            bm25_weight=settings.HYBRID_BM25_WEIGHT,
            semantic_weight=settings.HYBRID_SEMANTIC_WEIGHT,
        )

    candidate_retriever = TopKCandidateRetriever(
        filtered_retriever=filtered_ensemble,
        unfiltered_retriever=unfiltered_ensemble,
        candidate_k=candidate_k,
        min_filtered_results=settings.MIN_FILTERED_RESULTS,
    )

    if not use_reranker:
        return candidate_retriever.invoke(question)

    try:
        cross_encoder = reranker_model or get_reranker_model()
        compressor = CrossEncoderReranker(
            model=cross_encoder,
            top_n=rerank_top_n,
        )
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=candidate_retriever,
        )
        return compression_retriever.invoke(question)
    except Exception as exc:
        print(f"Reranker unavailable, falling back to hybrid ranking: {exc}")
        return candidate_retriever.invoke(question)
