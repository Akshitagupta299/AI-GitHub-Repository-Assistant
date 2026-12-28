from typing import List

from app.services.ingestion.chunking.base import classify_file
from app.services.ingestion.chunking.code_chunker import chunk_code_file
from app.services.ingestion.chunking.doc_chunker import chunk_doc_file
from app.services.ingestion.chunking.utility_chunker import chunk_utility_file


def create_chunks(repository_data: List[dict]) -> List[dict]:
    """
    Create searchable, context-preserving chunks from repository file records.

    Routes each file by category:
    - `code` -> Tree-sitter AST chunker (all supported languages)
    - `documentation` -> Heading-aware + recursive splitter
    - `utility` -> Single-chunk first with context-preserving overflow split
    """
    repository_chunks: List[dict] = []
    chunk_number = 1

    for file in repository_data:
        file_path = file["file_path"]
        file_name = file["name"]
        content = file["content"]

        if not content or not content.strip():
            continue

        category, language = classify_file(file_path, file_name)

        if category == "code":
            file_chunks = chunk_code_file(
                file_path=file_path,
                file_name=file_name,
                content=content,
                language=language,
            )
        elif category == "documentation":
            file_chunks = chunk_doc_file(
                file_path=file_path,
                file_name=file_name,
                content=content,
                language=language,
            )
        else:
            file_chunks = chunk_utility_file(
                file_path=file_path,
                file_name=file_name,
                content=content,
                language=language,
            )

        for chunk in file_chunks:
            chunk["chunk_number"] = chunk_number
            repository_chunks.append(chunk)
            chunk_number += 1

    return repository_chunks
