from typing import Dict


def build_prompt(
    question: str,
    retrieval_results: Dict,
) -> str:
    """
    Build the final prompt for Gemini using retrieved repository chunks
    together with their file path, symbol/section name, and type metadata.
    """
    documents = retrieval_results.get("documents", [[]])[0]
    metadatas = retrieval_results.get("metadatas", [[]])[0]

    formatted_blocks = []
    for index, document in enumerate(documents):
        meta = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
        file_path = meta.get("file_path", "unknown")
        name = meta.get("name", "unknown")
        chunk_type = meta.get("chunk_type", "unknown")
        language = meta.get("language", "unknown")

        formatted_blocks.append(
            f"[File: {file_path} | Type: {chunk_type} | Name: {name} | Language: {language}]\n"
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
