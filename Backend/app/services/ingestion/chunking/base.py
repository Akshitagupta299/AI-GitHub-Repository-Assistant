import math
import os
from typing import Dict, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter


CODE_LANGUAGE_BY_EXT: Dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "tsx",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".php": "php",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".kt": "kotlin",
    ".swift": "swift",
    ".cs": "c_sharp",
}

DOC_LANGUAGE_BY_EXT: Dict[str, str] = {
    ".md": "markdown",
    ".mdx": "markdown",
    ".rst": "restructuredtext",
    ".txt": "text",
}

UTILITY_LANGUAGE_BY_EXT: Dict[str, str] = {
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".conf": "text",
    ".env": "dotenv",
    ".sh": "bash",
    ".sql": "sql",
}


def estimate_tokens(text: str) -> int:
    """
    Fast, model-agnostic token estimate for source code and technical text.
    Uses ~3.5 characters per token as a conservative bound for code identifiers.
    """
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.5))


def classify_file(file_path: str, file_name: str) -> Tuple[str, str]:
    """
    Classify a repository file into `(category, language)`.

    Categories: `"code"`, `"documentation"`, `"utility"`.
    """
    lower_name = file_name.lower()

    if lower_name == "dockerfile" or lower_name.startswith("dockerfile."):
        return "utility", "dockerfile"

    if lower_name.startswith("docker-compose") and lower_name.endswith((".yml", ".yaml")):
        return "utility", "yaml"

    if lower_name == "makefile":
        return "utility", "makefile"

    if lower_name == "requirements.txt" or lower_name.startswith(".env"):
        return "utility", "text"

    if lower_name == "readme" or lower_name.startswith("readme."):
        _, ext = os.path.splitext(lower_name)
        return "documentation", DOC_LANGUAGE_BY_EXT.get(ext, "markdown")

    if lower_name == "license" or lower_name.startswith("license."):
        return "documentation", "text"

    _, ext = os.path.splitext(lower_name)

    if ext in CODE_LANGUAGE_BY_EXT:
        return "code", CODE_LANGUAGE_BY_EXT[ext]

    if ext in DOC_LANGUAGE_BY_EXT:
        return "documentation", DOC_LANGUAGE_BY_EXT[ext]

    if ext in UTILITY_LANGUAGE_BY_EXT:
        return "utility", UTILITY_LANGUAGE_BY_EXT[ext]

    return "utility", "text"


def make_chunk_record(
    *,
    file_path: str,
    name: str,
    chunk_type: str,
    language: str,
    content: str,
) -> dict:
    """Build a unified chunk dictionary (sequential `chunk_number` added later)."""
    return {
        "file_path": file_path,
        "name": name,
        "chunk_type": chunk_type,
        "language": language,
        "chunk": content,
    }


def recursive_split_text(
    text: str,
    max_tokens: int,
    overlap_tokens: int = 80,
    separators: Tuple[str, ...] = ("\n\n", "\n", ". ", " ", ""),
) -> List[str]:
    """
    Split `text` using LangChain's `RecursiveCharacterTextSplitter` bounded
    by `estimate_tokens` so chunks stay within `max_tokens`.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    if estimate_tokens(cleaned) <= max_tokens:
        return [cleaned]

    safe_overlap = min(overlap_tokens, max(0, max_tokens // 2))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_tokens,
        chunk_overlap=safe_overlap,
        length_function=estimate_tokens,
        separators=list(separators),
    )
    return [part.strip() for part in splitter.split_text(cleaned) if part.strip()]
