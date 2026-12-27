import os
from pathlib import Path
from typing import List

IGNORED_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    "venv",
    ".venv",
    "dist",
    "build",
    ".next",
    "target",
    ".idea",
    ".vscode",
}

IGNORED_FILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Cargo.lock",
    "uv.lock",
}

IGNORED_SUFFIXES = (
    ".min.js",
    ".min.css",
    ".map",
)

CODE_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cc",
    ".cxx",
    ".php",
    ".html",
    ".htm",
    ".css",
    ".go",
    ".rs",
    ".rb",
    ".kt",
    ".swift",
    ".cs",
}

DOC_EXTENSIONS = {
    ".md",
    ".mdx",
    ".rst",
    ".txt",
}

UTILITY_EXTENSIONS = {
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".sh",
    ".sql",
}

ALLOWED_EXTENSIONS = CODE_EXTENSIONS | DOC_EXTENSIONS | UTILITY_EXTENSIONS

IMPORTANT_FILES = {
    "Dockerfile",
    "Makefile",
    "requirements.txt",
    ".env.example",
    "README",
    "LICENSE",
}


def is_supported_file(file_name: str) -> bool:
    """Return True if the file matches supported code, doc, or utility patterns."""
    lower_name = file_name.lower()

    if file_name in IGNORED_FILES or lower_name in IGNORED_FILES:
        return False

    if lower_name.endswith(IGNORED_SUFFIXES):
        return False

    if file_name in IMPORTANT_FILES:
        return True

    if (
        lower_name.startswith("dockerfile.")
        or lower_name.startswith("docker-compose")
        or lower_name.startswith("readme.")
    ):
        return True

    _, extension = os.path.splitext(lower_name)
    return extension in ALLOWED_EXTENSIONS


def get_repository_files(repository_path: str | Path) -> List[Path]:
    """Walk the repository and return sorted paths of supported files."""
    repo_root = Path(repository_path)
    repository_files: List[Path] = []

    for root, dirs, files in os.walk(repo_root):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)

        for file in sorted(files):
            if is_supported_file(file):
                repository_files.append(Path(root) / file)

    return repository_files


def read_repository(repository_path: str | Path) -> List[dict]:
    """
    Read supported files from a cloned repository.

    Returns a list of dicts with normalized relative `file_path`,
    `name`, and `content`.
    """
    repo_root = Path(repository_path).resolve()
    repository_files = get_repository_files(repo_root)
    repository_data: List[dict] = []

    for full_path in repository_files:
        try:
            content = full_path.read_text(encoding="utf-8")
            relative_path = full_path.resolve().relative_to(repo_root).as_posix()

            repository_data.append(
                {
                    "file_path": relative_path,
                    "name": full_path.name,
                    "content": content,
                }
            )
        except Exception as e:
            print(f"Could not read {full_path}: {e}")
            continue

    return repository_data
