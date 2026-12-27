from app.services.rag.gemini_service import generate_repository_answer
from app.services.rag.prompt_builder import build_prompt
from app.services.rag.retrieval_service import retrieve_relevant_chunks


def chat_with_repository(
    repository_name: str,
    question: str,
):
    try:
        retrieved_docs = retrieve_relevant_chunks(
            repository_name=repository_name,
            question=question,
        )

        if not retrieved_docs:
            return "I couldn't find any relevant information in this repository."

        prompt = build_prompt(
            question=question,
            retrieval_results=retrieved_docs,
        )

        return generate_repository_answer(prompt)

    except Exception as e:
        return f"Error: {str(e)}"
