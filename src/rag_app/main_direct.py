from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Support both `python -m src.rag_app.main_direct` and direct script execution.
if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.rag_app.qa_chain import get_chat_model
    from src.rag_app.settings import OPENAI_API_KEY
else:
    from .qa_chain import get_chat_model
    from .settings import OPENAI_API_KEY


def validate_startup() -> None:
    """Check only the prerequisites needed for direct LLM calls."""
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is missing. Add it to your .env file first.")


def get_direct_prompt() -> ChatPromptTemplate:
    """Build a simple prompt for the non-grounded direct LLM demo mode."""
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant. "
                "Answer the user's question directly using your general knowledge. "
                "This mode does not use retrieval or provided policy context.",
            ),
            (
                "human",
                "{question}",
            ),
        ]
    )


def get_direct_answer_chain():
    """Compose the direct prompt and chat model for the no-retrieval demo."""
    return get_direct_prompt() | get_chat_model() | StrOutputParser()


def generate_direct_answer(question: str) -> str:
    """Send the user question straight to the model without retrieval."""
    return get_direct_answer_chain().invoke({"question": question})


def run_terminal_app() -> None:
    """Run a simple terminal loop for the direct non-grounded demo mode."""
    validate_startup()

    print("Direct LLM demo is ready.")
    print("This mode does NOT use retrieval or source grounding.")
    print("Ask a question, or type 'exit' / 'quit' to stop.")

    while True:
        try:
            user_question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_question:
            print("Please enter a question.")
            continue

        if user_question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        try:
            answer = generate_direct_answer(user_question)
        except Exception as exc:
            print(f"Error: {exc}")
            continue

        print("\nAnswer:")
        print(answer)
        print("\nSources:")
        print("None. This mode does not use retrieval.")


if __name__ == "__main__":
    try:
        run_terminal_app()
    except ValueError as exc:
        print(f"Startup error: {exc}")
