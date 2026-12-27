import json
import os
import sys
import unittest
from pathlib import Path
from typing import List

import chromadb
from langchain_chroma import Chroma
from langchain_community.cross_encoders import BaseCrossEncoder
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

# Ensure Backend/ is on sys.path and required env vars exist for Settings()
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("DATABASE_URL", "sqlite:///./test.db")
os.environ.setdefault("SECRET_KEY", "test-secret")
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-key")

from app.services.rag.prompt_builder import build_prompt
from app.services.rag.retrieval_service import (
    code_tokenize,
    infer_metadata_filter,
    matches_metadata_filter,
    retrieve_relevant_chunks,
)


CASES_PATH = Path(__file__).resolve().parent / "fixtures" / "retrieval_test_cases.json"
TEST_CASES = json.loads(CASES_PATH.read_text(encoding="utf-8"))


class DeterministicTestEmbeddings(Embeddings):
    """Lightweight deterministic bag-of-hash embeddings for offline Chroma tests."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for tok in code_tokenize(text):
            vec[hash(tok) % self.dim] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


class OverlapCrossEncoder(BaseCrossEncoder):
    """Deterministic cross-encoder scorer based on token overlap with query."""

    def score(self, text_pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for query, doc_text in text_pairs:
            q_tokens = set(code_tokenize(query))
            d_tokens = set(code_tokenize(doc_text))
            overlap = len(q_tokens & d_tokens)
            scores.append(float(overlap))
        return scores


class TestRetrievalPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = [
            Document(page_content=item["page_content"], metadata=item["metadata"])
            for item in TEST_CASES["corpus_documents"]
        ]
        cls.client = chromadb.EphemeralClient()
        cls.vectorstore = Chroma.from_documents(
            documents=cls.docs,
            embedding=DeterministicTestEmbeddings(),
            collection_name="test_retrieval_repo",
            client=cls.client,
        )
        cls.reranker = OverlapCrossEncoder()

    def test_code_tokenizer_splits_snake_and_camel_case(self):
        for case in TEST_CASES["tokenizer_cases"]:
            tokens = set(code_tokenize(case["input"]))
            for expected in case["expected_tokens"]:
                self.assertIn(expected, tokens)

    def test_metadata_filter_inference_and_predicate(self):
        available_metas = [doc.metadata for doc in self.docs]

        for case in TEST_CASES["metadata_filter_cases"]:
            inferred = infer_metadata_filter(case["question"], available_metas)
            self.assertEqual(inferred, case["expected_filter"])

            if inferred is not None:
                matched = [m for m in available_metas if matches_metadata_filter(m, inferred)]
                self.assertGreaterEqual(len(matched), 1)

    def test_hybrid_retrieval_with_metadata_filtering_and_reranker(self):
        for case in TEST_CASES["hybrid_rerank_queries"]:
            results = retrieve_relevant_chunks(
                repository_name="test_retrieval_repo",
                question=case["question"],
                top_k=5,
                documents=self.docs,
                vectorstore=self.vectorstore,
                reranker_model=self.reranker,
                use_reranker=True,
            )
            self.assertGreaterEqual(len(results), 1, f"Failed query: {case['name']}")
            self.assertLessEqual(len(results), 5)

            if "expected_top_name" in case:
                self.assertEqual(results[0].metadata.get("name"), case["expected_top_name"])
            if "expected_file_path" in case:
                self.assertEqual(
                    results[0].metadata.get("file_path"), case["expected_file_path"]
                )
            if "expected_chunk_type" in case:
                self.assertEqual(
                    results[0].metadata.get("chunk_type"), case["expected_chunk_type"]
                )
            if "expected_any_names" in case:
                names = {doc.metadata.get("name") for doc in results}
                self.assertTrue(
                    names & set(case["expected_any_names"]),
                    f"Expected one of {case['expected_any_names']}, got {names}",
                )

    def test_reranker_failure_gracefully_falls_back_to_hybrid(self):
        class BrokenReranker(BaseCrossEncoder):
            def score(self, text_pairs: list[tuple[str, str]]) -> list[float]:
                raise RuntimeError("Simulated reranker outage")

        fallback_results = retrieve_relevant_chunks(
            repository_name="test_retrieval_repo",
            question="create_access_token verify_password",
            top_k=5,
            documents=self.docs,
            vectorstore=self.vectorstore,
            reranker_model=BrokenReranker(),
            use_reranker=True,
        )
        hybrid_results = retrieve_relevant_chunks(
            repository_name="test_retrieval_repo",
            question="create_access_token verify_password",
            top_k=5,
            documents=self.docs,
            vectorstore=self.vectorstore,
            use_reranker=False,
        )
        self.assertGreaterEqual(len(fallback_results), 1)
        self.assertEqual(
            [d.metadata.get("name") for d in fallback_results],
            [d.metadata.get("name") for d in hybrid_results],
        )
        self.assertIn("login", {d.metadata.get("name") for d in fallback_results})

    def test_prompt_builder_accepts_langchain_documents(self):
        results = retrieve_relevant_chunks(
            repository_name="test_retrieval_repo",
            question="How does login verify password?",
            top_k=5,
            documents=self.docs,
            vectorstore=self.vectorstore,
            reranker_model=self.reranker,
            use_reranker=True,
        )
        prompt = build_prompt(
            question="How does login verify password?",
            retrieval_results=results,
        )
        self.assertIn("[File: Backend/app/routes/user.py", prompt)
        self.assertIn("verify_password", prompt)


if __name__ == "__main__":
    unittest.main()
