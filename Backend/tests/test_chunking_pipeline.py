import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure Backend/ is on sys.path and required env vars exist for Settings()
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("DATABASE_URL", "sqlite:///./test.db")
os.environ.setdefault("SECRET_KEY", "test-secret")
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-key")

from app.services.ingestion.chunking import create_chunks
from app.services.ingestion.chunking.code_chunker import chunk_code_file
from app.services.ingestion.chunking.doc_chunker import chunk_doc_file
from app.services.ingestion.chunking.utility_chunker import chunk_utility_file
from app.services.ingestion.repository_reader import read_repository
from app.services.rag.embedding_service import (
    CODE_PASSAGE_PREFIX,
    DOC_PASSAGE_PREFIX,
    format_chunk_for_embedding,
)
from app.services.rag.prompt_builder import build_prompt


CASES_PATH = Path(__file__).resolve().parent / "fixtures" / "chunking_test_cases.json"
TEST_CASES = json.loads(CASES_PATH.read_text(encoding="utf-8"))

REQUIRED_CHUNK_KEYS = {
    "file_path",
    "name",
    "chunk_type",
    "language",
    "chunk_number",
    "chunk",
}


class TestRepositoryReader(unittest.TestCase):
    def test_reads_supported_and_ignores_noise(self):
        case = TEST_CASES["repository_reader"]

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for item in case["files"]:
                target = root / item["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(item["content"], encoding="utf-8")

            files = read_repository(root)
            paths = {f["file_path"] for f in files}
            self.assertEqual(paths, set(case["expected_paths"]))


class TestCodeChunker(unittest.TestCase):
    def test_python_module_function_and_small_class_without_duplication(self):
        case = TEST_CASES["code_chunker"]["python_small_class"]
        chunks = create_chunks(
            [
                {
                    "file_path": case["file_path"],
                    "name": case["name"],
                    "content": case["content"],
                }
            ]
        )
        self.assertTrue(all(REQUIRED_CHUNK_KEYS.issubset(c.keys()) for c in chunks))

        types_and_names = [(c["chunk_type"], c["name"]) for c in chunks]
        for pair in case["expected_present"]:
            self.assertIn(tuple(pair), types_and_names)
        for pair in case["expected_absent"]:
            self.assertNotIn(tuple(pair), types_and_names)

        dec = case["decorator_check"]
        target_chunk = next(c for c in chunks if c["name"] == dec["chunk_name"])
        self.assertIn(dec["expected_substring"], target_chunk["chunk"])

    def test_large_python_class_splits_into_overview_and_methods(self):
        case = TEST_CASES["code_chunker"]["python_large_class"]
        methods = "\n".join(
            f"    def method_{i}(self):\n"
            + ("        x = 1\n" * case["lines_per_method"])
            + "        return x\n"
            for i in range(case["method_count"])
        )
        large_class = f"class {case['class_name']}:\n    version = '1.0'\n\n{methods}"

        chunks = chunk_code_file(
            file_path=case["file_path"],
            file_name=case["name"],
            content=large_class,
            language=case["language"],
            max_tokens=case["max_tokens"],
        )
        types_and_names = [(c["chunk_type"], c["name"]) for c in chunks]
        for pair in case["expected_present"]:
            self.assertIn(tuple(pair), types_and_names)

    def test_multilanguage_treesitter_chunking(self):
        for sample in TEST_CASES["code_chunker"]["multilanguage_samples"]:
            chunks = create_chunks(
                [
                    {
                        "file_path": sample["file_path"],
                        "name": sample["name"],
                        "content": sample["content"],
                    }
                ]
            )
            self.assertGreaterEqual(
                len(chunks), 1, f"Expected chunks for {sample['file_path']}"
            )
            self.assertTrue(
                all(c["language"] == sample["expected_language"] for c in chunks),
                f"Language mismatch for {sample['file_path']}: {[c['language'] for c in chunks]}",
            )


class TestDocAndUtilityChunkers(unittest.TestCase):
    def test_markdown_heading_breadcrumbs_and_fence_safety(self):
        case = TEST_CASES["doc_chunker"]["heading_breadcrumbs"]
        chunks = chunk_doc_file(
            file_path=case["file_path"],
            file_name=case["file_name"],
            content=case["content"],
            language=case["language"],
            max_tokens=case["max_tokens"],
        )
        names = [c["name"] for c in chunks]
        self.assertEqual(names, case["expected_names"])

    def test_markdown_recursive_split_preserves_context(self):
        case = TEST_CASES["doc_chunker"]["recursive_overflow"]
        long_body = "\n\n".join(
            f"Paragraph {i}: " + ("word " * case["words_per_paragraph"])
            for i in range(case["paragraph_count"])
        )
        md = f"# Guide\n\n## Setup\n\n{long_body}\n"

        chunks = chunk_doc_file(
            file_path=case["file_path"],
            file_name=case["file_name"],
            content=md,
            language=case["language"],
            max_tokens=case["max_tokens"],
            overlap_tokens=case["overlap_tokens"],
        )
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertIn(case["expected_context_header"], chunk["chunk"])

    def test_utility_single_chunk_and_dockerfile_overflow_split(self):
        small = TEST_CASES["utility_chunker"]["small_dockerfile"]
        small_chunks = chunk_utility_file(
            file_path=small["file_path"],
            file_name=small["file_name"],
            content=small["content"],
            language=small["language"],
            max_tokens=small["max_tokens"],
        )
        self.assertEqual(len(small_chunks), small["expected_chunk_count"])
        self.assertEqual(small_chunks[0]["chunk_type"], small["expected_chunk_type"])

        large = TEST_CASES["utility_chunker"]["large_dockerfile"]
        large_docker = "".join(
            f"{stage['header']}\n" + (f"{stage['step']}\n" * stage["repeat"])
            for stage in large["stages"]
        )
        overflow_chunks = chunk_utility_file(
            file_path=large["file_path"],
            file_name=large["file_name"],
            content=large_docker,
            language=large["language"],
            max_tokens=large["max_tokens"],
            overlap_tokens=large["overlap_tokens"],
        )
        self.assertGreaterEqual(len(overflow_chunks), 2)
        self.assertTrue(
            all(large["expected_context_substring"] in c["chunk"] for c in overflow_chunks)
        )

    def test_utility_json_overflow_uses_recursive_json_splitter(self):
        case = TEST_CASES["utility_chunker"]["large_json"]
        big_json = json.dumps(
            {
                "scripts": {"build": ("vite build && " * case["repeat_count"]) + "done"},
                "dependencies": {"react": "19.0.0 " * case["repeat_count"]},
            }
        )
        chunks = chunk_utility_file(
            file_path=case["file_path"],
            file_name=case["file_name"],
            content=big_json,
            language=case["language"],
            max_tokens=case["max_tokens"],
        )
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(
            all(case["expected_context_substring"] in c["chunk"] for c in chunks)
        )


class TestRagFormatting(unittest.TestCase):
    def test_asymmetric_embedding_formatting_and_prompt_builder(self):
        case = TEST_CASES["rag_formatting"]
        code_chunk = case["code_chunk"]
        doc_chunk = case["doc_chunk"]

        self.assertTrue(
            format_chunk_for_embedding(code_chunk).startswith(CODE_PASSAGE_PREFIX)
        )
        self.assertTrue(
            format_chunk_for_embedding(doc_chunk).startswith(DOC_PASSAGE_PREFIX)
        )

        prompt = build_prompt(
            question=case["question"],
            retrieval_results={
                "documents": [[code_chunk["chunk"]]],
                "metadatas": [
                    [
                        {
                            "file_path": code_chunk["file_path"],
                            "name": code_chunk["name"],
                            "chunk_type": code_chunk["chunk_type"],
                            "language": code_chunk["language"],
                        }
                    ]
                ],
            },
        )
        for expected in case["expected_prompt_substrings"]:
            self.assertIn(expected, prompt)

    def test_routes_and_orchestrator_import_cleanly(self):
        from app.routes import chat, user
        from app.services.rag.orchestrator_service import chat_with_repository

        self.assertTrue(callable(chat_with_repository))
        self.assertTrue(hasattr(user, "router"))
        self.assertTrue(hasattr(chat, "router"))


if __name__ == "__main__":
    unittest.main()
