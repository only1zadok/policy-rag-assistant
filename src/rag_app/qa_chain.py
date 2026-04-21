from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

# Support both `python -m src.rag_app.qa_chain` and direct imports.
if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.rag_app.retriever import get_retriever
    from src.rag_app.settings import CHAT_MODEL, OPENAI_API_KEY
else:
    from .retriever import get_retriever
    from .settings import CHAT_MODEL, OPENAI_API_KEY


FALLBACK_ANSWER = "I am afraid, I am not able to help with that at this time."


def get_chat_model() -> ChatOpenAI:
    """Create the chat model used for grounded policy answers."""
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is missing. Add it to your .env file.")

    return ChatOpenAI(
        model=CHAT_MODEL,
        api_key=OPENAI_API_KEY,
        temperature=0,
    )


def get_qa_prompt() -> ChatPromptTemplate:
    """Build a strict prompt that only allows answers grounded in retrieved context."""
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a careful policy question-answering assistant. "
                "In your first response, you are to be customer friendly while still answering the main context of the question, for example you can say, yes I would you love to help you with that or hello how can I help you today, it all depends on the context of the question"
                "Understand the question and be conversational about it based on the supplied context"
                "Answer using only the supplied context. "
                "Do not use outside knowledge. "
                "Do not guess, infer unsupported facts, or invent policy details. "
                f'If the answer is not in the supplied context, first check to see if this is a friendly introductory message, respond with exactly: "{FALLBACK_ANSWER}"',
            ),
            (
                "human",
                "Question: {question}\n\n"
                "Context:\n{context}",
            ),
        ]
    )


def format_documents(documents: list[Document]) -> str:
    """Format retrieved documents into a single context string for the LLM."""
    formatted_sections: list[str] = []

    for document_number, document in enumerate(documents, start=1):
        document_name = document.metadata.get("document_name", "document")
        chunk_index = document.metadata.get("chunk_index", "unknown")
        formatted_sections.append(
            f"[Source {document_number} | document_name={document_name} | "
            f"chunk_index={chunk_index}]\n{document.page_content}"
        )

    return "\n\n".join(formatted_sections)


def get_answer_chain():
    """Compose the prompt, chat model, and string parser with current LangChain APIs."""
    return get_qa_prompt() | get_chat_model() | StrOutputParser()


def answer_question(question: str, k: int = 4) -> dict[str, Any]:
    """Retrieve policy chunks, generate a grounded answer, and return both."""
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
