from typing import List

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    MarkdownTextSplitter,
    RecursiveCharacterTextSplitter,
)

from app.config.settings import settings
from app.services.ingestion.chunking.base import estimate_tokens, make_chunk_record


MARKDOWN_HEADERS = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
    ("####", "h4"),
]

_HEADER_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=MARKDOWN_HEADERS,
    strip_headers=False,
)


def _format_breadcrumb(metadata: dict, fallback: str) -> str:
    titles = [metadata[key] for _, key in MARKDOWN_HEADERS if metadata.get(key)]
    return " > ".join(titles) if titles else fallback


def chunk_doc_file(
    *,
    file_path: str,
    file_name: str,
    content: str,
    language: str,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> List[dict]:
    """
    Chunk documentation files using LangChain splitters:
    - Markdown: `MarkdownHeaderTextSplitter` for structure-aware splitting,
      with `MarkdownTextSplitter` (recursive) when a section exceeds `max_tokens`.
    - Plain text / RST: `RecursiveCharacterTextSplitter` bounded by token budget.
    """
    cleaned = content.strip()
    if not cleaned:
        return []

    budget = max_tokens or settings.DOC_CHUNK_MAX_TOKENS
    overlap = (
        overlap_tokens
        if overlap_tokens is not None
        else settings.DOC_CHUNK_OVERLAP_TOKENS
    )
    safe_overlap = min(overlap, max(0, budget // 2))

    if language == "markdown":
        header_docs = _HEADER_SPLITTER.split_text(cleaned)
        sections = [
            (_format_breadcrumb(doc.metadata, file_name), doc.page_content.strip())
            for doc in header_docs
            if doc.page_content and doc.page_content.strip()
        ]
    else:
        sections = [(file_name, cleaned)]

    if not sections:
        sections = [(file_name, cleaned)]

    chunks: List[dict] = []

    for breadcrumb, section_text in sections:
        if estimate_tokens(section_text) <= budget:
            chunks.append(
                make_chunk_record(
                    file_path=file_path,
                    name=breadcrumb,
                    chunk_type="documentation",
                    language=language,
                    content=section_text,
                )
            )
            continue

        header = f"File: {file_path} | Section: {breadcrumb}\n\n"
        sub_budget = max(128, budget - estimate_tokens(header))
        sub_overlap = min(safe_overlap, max(0, sub_budget // 2))

        splitter_cls = (
            MarkdownTextSplitter
            if language == "markdown"
            else RecursiveCharacterTextSplitter
        )
        splitter = splitter_cls(
            chunk_size=sub_budget,
            chunk_overlap=sub_overlap,
            length_function=estimate_tokens,
        )
        sub_parts = [p.strip() for p in splitter.split_text(section_text) if p.strip()]

        total = len(sub_parts)
        for idx, part in enumerate(sub_parts, start=1):
            part_name = f"{breadcrumb} (part {idx}/{total})" if total > 1 else breadcrumb
            body = f"{header}{part}" if total > 1 else part
            chunks.append(
                make_chunk_record(
                    file_path=file_path,
                    name=part_name,
                    chunk_type="documentation",
                    language=language,
                    content=body,
                )
            )

    return chunks
