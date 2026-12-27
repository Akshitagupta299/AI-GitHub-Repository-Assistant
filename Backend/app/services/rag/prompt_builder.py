from typing import Dict, List, Union

from langchain_core.documents import Document


def build_prompt(
    question: str,
    retrieval_results: Union[List[Document], Dict],
) -> str:
    """
    Build the final prompt for Gemini using retrieved repository chunks
    together with their file path, symbol/section name, and type metadata.
    """
    formatted_blocks: List[str] = []

    if isinstance(retrieval_results, list):
        for doc in retrieval_results:
            meta = doc.metadata or {}
            formatted_blocks.append(
                f"[File: {meta.get('file_path', 'unknown')} | "
                f"Type: {meta.get('chunk_type', 'unknown')} | "
                f"Name: {meta.get('name', 'unknown')} | "
                f"Language: {meta.get('language', 'unknown')}]\n"
                f"{doc.page_content}"
            )
    else:
        documents = retrieval_results.get("documents", [[]])[0]
        metadatas = retrieval_results.get("metadatas", [[]])[0]

        for index, document in enumerate(documents):
            meta = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
            formatted_blocks.append(
                f"[File: {meta.get('file_path', 'unknown')} | "
                f"Type: {meta.get('chunk_type', 'unknown')} | "
                f"Name: {meta.get('name', 'unknown')} | "
                f"Language: {meta.get('language', 'unknown')}]\n"
                f"{document}"
            )

    context = "\n\n------------------------\n\n".join(formatted_blocks)

    return f"""
    You are an AI assistant that helps developers understand GitHub repositories.

    Rules:
    - Answer only using the provided repository context.
    - Reference exact file paths and symbol names from the context when relevant.
    - If the answer is not present, say:
    "I couldn't find that information in the repository."
    - Keep your answers clear and concise.

    User Question:

    {question}

    Repository Context:

    {context}
    """
