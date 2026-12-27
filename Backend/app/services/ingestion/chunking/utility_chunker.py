import json
import re
from typing import List, Tuple

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    RecursiveJsonSplitter,
)

from app.config.settings import settings
from app.services.ingestion.chunking.base import estimate_tokens, make_chunk_record


DOCKER_FROM_PATTERN = re.compile(r"^\s*FROM\s+.+", re.IGNORECASE)


def _split_dockerfile_stages(content: str) -> List[Tuple[str, str]]:
    lines = content.splitlines()
    stages: List[Tuple[str, str]] = []
    current_label = "Dockerfile"
    current_lines: List[str] = []

    for line in lines:
        if DOCKER_FROM_PATTERN.match(line) and current_lines:
            stage_text = "\n".join(current_lines).strip()
            if stage_text:
                stages.append((current_label, stage_text))
            current_label = line.strip()
            current_lines = [line]
            continue

        if DOCKER_FROM_PATTERN.match(line):
            current_label = line.strip()
        current_lines.append(line)

    tail = "\n".join(current_lines).strip()
    if tail:
        stages.append((current_label, tail))

    return stages


def _langchain_recursive_split(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    separators: List[str] | None = None,
) -> List[str]:
    safe_overlap = min(overlap_tokens, max(0, max_tokens // 2))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_tokens,
        chunk_overlap=safe_overlap,
        length_function=estimate_tokens,
        separators=separators or ["\n\n", "\n", " ", ""],
    )
    return [part.strip() for part in splitter.split_text(text) if part.strip()]


def chunk_utility_file(
    *,
    file_path: str,
    file_name: str,
    content: str,
    language: str,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> List[dict]:
    """
    Chunk Dockerfile and utility/config files:
    - Keep as a single chunk when within `max_tokens`.
    - On overflow, use LangChain splitters (`RecursiveJsonSplitter` for JSON,
      stage-aware + `RecursiveCharacterTextSplitter` for Dockerfiles, and
      `RecursiveCharacterTextSplitter` for YAML/TOML/Makefile/text) while
      preserving file/stage context in every part.
    """
    cleaned = content.strip()
    if not cleaned:
        return []

    budget = max_tokens or settings.UTILITY_CHUNK_MAX_TOKENS
    overlap = (
        overlap_tokens
        if overlap_tokens is not None
        else settings.UTILITY_CHUNK_OVERLAP_TOKENS
    )

    if estimate_tokens(cleaned) <= budget:
        return [
            make_chunk_record(
                file_path=file_path,
                name=file_name,
                chunk_type="utility",
                language=language,
                content=cleaned,
            )
        ]

    raw_parts: List[Tuple[str, str]] = []

    if language == "dockerfile":
        for stage_label, stage_text in _split_dockerfile_stages(cleaned):
            if estimate_tokens(stage_text) <= budget:
                raw_parts.append((stage_label, stage_text))
            else:
                header = f"# File: {file_path} | Stage: {stage_label}\n"
                sub_budget = max(128, budget - estimate_tokens(header))
                for sub in _langchain_recursive_split(stage_text, sub_budget, overlap):
                    raw_parts.append((stage_label, f"{header}{sub}"))

    elif language == "json":
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                json_splitter = RecursiveJsonSplitter(
                    max_chunk_size=max(200, int((budget - 30) * 3.5))
                )
                for part in json_splitter.split_text(json_data=parsed):
                    if part.strip():
                        raw_parts.append((file_name, part.strip()))
        except Exception:
            raw_parts = []

        if not raw_parts:
            for part in _langchain_recursive_split(cleaned, max(128, budget - 30), overlap):
                raw_parts.append((file_name, part))

    else:
        # Prefer top-level YAML/TOML/Makefile block boundaries before newlines
        separators = (
            ["\n\n", "\n", " ", ""]
            if language not in {"yaml", "toml"}
            else ["\n\n", "\n[", "\n", " ", ""]
        )
        for part in _langchain_recursive_split(
            cleaned, max(128, budget - 30), overlap, separators=separators
        ):
            raw_parts.append((file_name, part))

    total = len(raw_parts)
    chunks: List[dict] = []
    for idx, (label, part_text) in enumerate(raw_parts, start=1):
        context_header = f"# File: {file_path} (Part {idx}/{total})\n"
        content_with_ctx = (
            part_text
            if part_text.startswith("# File:")
            else f"{context_header}{part_text}"
        )
        part_name = f"{label} (part {idx}/{total})" if total > 1 else label
        chunks.append(
            make_chunk_record(
                file_path=file_path,
                name=part_name,
                chunk_type="utility",
                language=language,
                content=content_with_ctx,
            )
        )

    return chunks
