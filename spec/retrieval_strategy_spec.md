# Hybrid Retrieval, Metadata Filtering & Reranking Specification

## 1. Overview

This specification defines the **retrieval pipeline** for **Repix**, extending the chunking and embedding pipeline documented in [chunking_strategy_spec.md](./chunking_strategy_spec.md).

The retrieval stage combines:
1. **Metadata-driven search-space reduction** (pre-filtering by chunk type, language, or file path when query intent is clear).
2. **Hybrid retrieval** via **LangChain** (`BM25Retriever` for lexical/identifier matching + `Chroma` dense vector retriever using `jinaai/jina-code-embeddings-0.5b`, fused with `EnsembleRetriever`).
3. **Cross-encoder reranking** via **LangChain** (`ContextualCompressionRetriever` + `CrossEncoderReranker` + `HuggingFaceCrossEncoder`) after fetching the top candidates.

```text
User Question
   ↓
Metadata Filter Inference (chunk_type / language / file_path)
   ↓
┌──────────────────────────────────────────────────────────┐
│ LangChain EnsembleRetriever (RRF Hybrid Fusion)          │
│  ├─ Lexical Branch: BM25Retriever (k=5, code-tokenized)  │
│  └─ Semantic Branch: Chroma + jina-code-embeddings-0.5b  │
│                      (k=5, asymmetric query prefix)      │
└──────────────────────────┬───────────────────────────────┘
                           ↓  Top candidates (deduplicated)
┌──────────────────────────────────────────────────────────┐
│ LangChain ContextualCompressionRetriever                 │
│  └─ CrossEncoderReranker (HuggingFaceCrossEncoder)       │
│     Scores (query, metadata + chunk) pairs               │
└──────────────────────────┬───────────────────────────────┘
                           ↓  Final top_n chunks
Prompt Builder (with File / Type / Name / Language)
   ↓
Gemini 2.5 Flash
```

---

## 2. Chunk Metadata & Search-Space Reduction

Every chunk indexed by the ingestion pipeline carries structured metadata in ChromaDB:

```python
{
    "file_path": str,      # e.g., "Backend/app/routes/user.py"
    "name": str,           # Symbol name, heading breadcrumb, or filename
    "chunk_type": str,     # "module" | "function" | "class" | "method" | "documentation" | "utility" | "code"
    "language": str,       # e.g., "python", "tsx", "java", "markdown", "dockerfile", "json"
    "chunk_number": int,   # Sequential chunk index
}
```

### 2.1 Metadata Filter Inference Rules
Before querying, a lightweight metadata filter resolver inspects the user's question and builds an optional filter dictionary to narrow the search space:

| Query Signal / Intent | Metadata Filter Applied | Example Question |
| :--- | :--- | :--- |
| Documentation / overview / setup keywords (`readme`, `setup`, `install`, `architecture`, `license`, `documentation`) | `chunk_type == "documentation"` | *"How do I install and run this repo?"* |
| Config / container / dependency keywords (`dockerfile`, `docker`, `dependencies`, `requirements`, `env`, `makefile`, `config`) | `chunk_type == "utility"` | *"What Python packages or Docker base image are used?"* |
| Explicit language mention (`python`, `java`, `javascript`, `typescript`, `react`/`tsx`, `cpp`, `php`, `html`, `css`) | `language == <detected_language>` | *"How is authentication handled in the Python backend?"* |
| Explicit file path or filename mention (`user.py`, `App.tsx`, `Dockerfile`) | `file_path` match (exact or suffix match) | *"What endpoints are defined in user.py?"* |
| General / multi-aspect code question | No restrictive filter (full repository search) | *"How does the question-answering flow work?"* |

### 2.2 Safe Fallback Guarantee
- Both the **dense Chroma retriever** (via `search_kwargs={"k": 5, "filter": chroma_filter}`) and the **lexical BM25 retriever** (by filtering the repository's `Document` list with the same predicate before indexing/querying) must apply the **exact same metadata filter**.
- If a filtered query yields fewer than `MIN_FILTERED_RESULTS` (default `2`), automatically fall back to an **unfiltered repository-wide hybrid query** so overly narrow filters never hide valid answers.

---

## 3. Hybrid Retrieval (Lexical + Semantic via LangChain)

### 3.1 Semantic Branch — `Chroma` (`langchain-chroma`)
- **Vector Store:** LangChain `Chroma` wrapper attached to the existing `chromadb.PersistentClient` (`settings.CHROMA_DB_PATH`).
- **Embedding Adapter:** Custom LangChain `Embeddings` wrapper around the shared `jinaai/jina-code-embeddings-0.5b` singleton (`model_loader.py`):
  - `embed_query(text)` prepends `"Find the most relevant code snippet or documentation given the following query:\n"` and normalizes the vector.
  - `embed_documents(texts)` uses the indexing passage prefix (`"Candidate code snippet:\n"` / `"Documentation or configuration:\n"`).
- **Candidate Count:** `k = 5` (`RETRIEVAL_SEMANTIC_K = 5`), optionally scoped with `filter`.

### 3.2 Lexical Branch — `BM25Retriever` (`langchain-community` + `rank_bm25`)
- **Purpose:** Captures exact symbol names, environment variables, error messages, API paths, and config keys (e.g., `CHROMA_DB_PATH`, `OAuth2PasswordRequestForm`, `/analyze-repository`) where pure dense embeddings can under-rank exact tokens.
- **Code-Aware Preprocessing (`preprocess_func`):**
  - Tokenize text by splitting identifiers on whitespace, punctuation (`/`, `.`, `:`, `(`, `)`), `snake_case` (`_`), and `camelCase` / `PascalCase` boundaries, lowercased, while also keeping the original compound identifier token so both exact and sub-token matches score well.
- **Document Source:** Built from the ChromaDB collection's stored `documents` and `metadatas` (cached per repository collection, or filtered dynamically when metadata pre-filtering is active), enriching each LangChain `Document.page_content` with `file_path` and `name` for lexical matching.
- **Candidate Count:** `bm25_retriever.k = 5` (`RETRIEVAL_LEXICAL_K = 5`).

### 3.3 Hybrid Fusion — `EnsembleRetriever`
- Combines `BM25Retriever` and `Chroma.as_retriever(...)` via Reciprocal Rank Fusion (RRF):
  ```python
  ensemble_retriever = EnsembleRetriever(
      retrievers=[bm25_retriever, semantic_retriever],
      weights=[0.4, 0.6],
  )
  ```
- **Default Weights:** `0.4` lexical (BM25) / `0.6` semantic (dense), configurable in `settings.py`.
- **Candidate Pool:** Fetches the top `5` candidates per branch, deduplicates by `(file_path, chunk_number)`, and passes the merged top candidates (or top `5` fused candidates via `HYBRID_TOP_K = 5`) into the reranker.

---

## 4. Reranking Stage (LangChain Cross-Encoder)

After fetching the top candidates from `EnsembleRetriever`, apply a second-stage **cross-encoder reranker** using LangChain's `ContextualCompressionRetriever` + `CrossEncoderReranker`:

```python
cross_encoder = HuggingFaceCrossEncoder(model_name=settings.RERANKER_MODEL_NAME)
compressor = CrossEncoderReranker(model=cross_encoder, top_n=settings.RERANK_TOP_N)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=ensemble_retriever,
)
```

### Configuration & Behavior
- **Reranker Model (`RERANKER_MODEL_NAME`):**
  - Default recommended: `BAAI/bge-reranker-base` (strong multilingual/technical cross-encoder).
  - Lightweight CPU fallback option: `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Shared Singleton Loading:** Load `HuggingFaceCrossEncoder` once in `model_loader.py` (just like `jinaai/jina-code-embeddings-0.5b`) to avoid reloading weights on every `/chat` request.
- **Candidate Input vs. Output:**
  - `EnsembleRetriever` supplies the fetched candidate pool (top `5` fused chunks, or configurable up to `10` if broader recall before reranking is desired).
  - `CrossEncoderReranker` scores each `(question, chunk_text)` pair jointly and returns the ordered top `RERANK_TOP_N` chunks (default `5` to re-order all 5 fetched chunks by cross-encoder relevance, or `3`–`5` for tighter prompt context).
- **Graceful Degradation:** If the reranker model is unavailable or fails, fall back cleanly to the `EnsembleRetriever` ranking rather than failing the user's `/chat` request.

---

## 5. Prompt Construction (`prompt_builder.py`)

Each reranked LangChain `Document` preserves its `metadata` (`file_path`, `name`, `chunk_type`, `language`).  
`prompt_builder.py` formats each returned `Document` as:

```text
[File: <file_path> | Type: <chunk_type> | Name: <name> | Language: <language>]
<page_content>
```

and passes the ordered context blocks to Gemini (`gemini-2.5-flash`).

---

## 6. Dependencies & Affected Files

### Dependencies (`Backend/requirements.txt`)
- `langchain`
- `langchain-community`
- `langchain-chroma`
- `langchain-classic` *(for `EnsembleRetriever`, `ContextualCompressionRetriever`, and `CrossEncoderReranker` in LangChain v1.x)*
- `rank-bm25`

### Configuration (`Backend/app/config/settings.py`)
- `RETRIEVAL_LEXICAL_K: int = 5`
- `RETRIEVAL_SEMANTIC_K: int = 5`
- `HYBRID_BM25_WEIGHT: float = 0.4`
- `HYBRID_SEMANTIC_WEIGHT: float = 0.6`
- `MIN_FILTERED_RESULTS: int = 2`
- `RERANKER_MODEL_NAME: str = "BAAI/bge-reranker-base"`
- `RERANK_TOP_N: int = 5`

### Backend Service Updates (`Backend/app/services/rag/`)
1. `model_loader.py` — Add cached singleton loader for `HuggingFaceCrossEncoder` alongside `jinaai/jina-code-embeddings-0.5b`, plus a LangChain `Embeddings` adapter.
2. `vector_database.py` — Expose LangChain `Chroma` retriever factory and helper to fetch stored `Document`s + `metadatas` for `BM25Retriever`.
3. `retrieval_service.py` — Implement metadata filter inference, code-aware `BM25Retriever`, `EnsembleRetriever`, `ContextualCompressionRetriever` + `CrossEncoderReranker`, and unfiltered fallback.
4. `prompt_builder.py` — Accept LangChain `Document` objects (or normalized retrieval dicts) and render metadata headers.
5. `orchestrator_service.py` — Pass retrieved `Document`s into `build_prompt` cleanly.
