from app.services.rag.gemini_service import generate_repository_answer
from app.services.rag.prompt_builder import build_prompt
from app.services.rag.retrieval_service import retrieve_relevant_chunks
from app.services.rag.vector_database import get_repository_collection


def chat_with_repository(
    repository_name: str,
    question: str,
):
    try:
        collection = get_repository_collection(repository_name)

        retrieval_results = retrieve_relevant_chunks(
            collection=collection,
            question=question,
        )

        if not retrieval_results["documents"][0]:
            return "I couldn't find any relevant information in this repository."

        prompt = build_prompt(
            question=question,
            retrieval_results=retrieval_results,
        )

        return generate_repository_answer(prompt)

    except Exception as e:
        return f"Error: {str(e)}"
