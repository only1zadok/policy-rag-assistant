from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.documents import Document

# Support both `python -m src.rag_app.main` and direct script execution.
if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.rag_app.qa_chain import FALLBACK_ANSWER, format_documents, get_answer_chain
    from src.rag_app.retriever import get_retriever
    from src.rag_app.settings import CHROMA_DIR, OPENAI_API_KEY, POLICY_FILE_PATH
else:
    from .qa_chain import FALLBACK_ANSWER, format_documents, get_answer_chain
    from .retriever import get_retriever
    from .settings import CHROMA_DIR, OPENAI_API_KEY, POLICY_FILE_PATH


def validate_startup() -> None:
    """Check the key local prerequisites before starting the terminal app."""
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is missing. Add it to your .env file first.")

    if not POLICY_FILE_PATH.exists():
        raise FileNotFoundError(
            f"Source document not found at {POLICY_FILE_PATH.resolve()}. "
            "Restore the configured text file, then rerun Phase 2 and Phase 3."
        )

    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            f"Chroma index not found at {CHROMA_DIR.resolve()}. "
            "Run Phase 3 indexing before starting the app."
        )


def generate_answer(question: str, k: int = 5) -> dict[str, object]:
    """Retrieve policy chunks first, then run the QA chain over that context."""
    retriever = get_retriever(k=k)
    source_documents = retriever.invoke(question)

    if not source_documents:
        return {
            "answer": FALLBACK_ANSWER,
            "source_documents": [],
        }

    context = format_documents(source_documents)
    answer = get_answer_chain().invoke(
        {
            "question": question,
            "context": context,
        }
    )

    return {
        "answer": answer,
        "source_documents": source_documents,
    }


def build_source_line(document: Document) -> str:
    """Return a compact one-line source summary for terminal output."""
    document_name = document.metadata.get("document_name", "document")
    chunk_index = document.metadata.get("chunk_index", "unknown")
    start_index = document.metadata.get("start_index", "unknown")
    snippet = " ".join(document.page_content.split())[:120]

    return (
        f"{document_name} | chunk_index={chunk_index} | "
        f"start_index={start_index} | {snippet}..."
    )


def run_terminal_app() -> None:
    """Run the interactive question loop until the user exits."""
    validate_startup()

    print("RAG policy assistant is ready.")
    print("Ask a question about the policy, or type 'exit' / 'quit' to stop.")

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
            result = generate_answer(user_question)
        except Exception as exc:
            print(f"Error: {exc}")
            continue

        answer = result["answer"]
        source_documents = result["source_documents"]

        print("\nAnswer:")
        print(answer)
        print("\nSources:")

        if not source_documents:
            print("No source documents were retrieved.")
            continue

        for document_number, document in enumerate(source_documents, start=1):
            print(f"{document_number}. {build_source_line(document)}")


if __name__ == "__main__":
    try:
        run_terminal_app()
    except (FileNotFoundError, ValueError) as exc:
        print(f"Startup error: {exc}")
