from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.rag_app.settings import CHAT_MODEL, OPENAI_API_KEY
else:
    from .settings import CHAT_MODEL, OPENAI_API_KEY


def get_chat_model() -> ChatOpenAI:
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is missing. Add it to your .env file.")

    return ChatOpenAI(
        model=CHAT_MODEL,
        api_key=OPENAI_API_KEY,
        temperature=0,
    )


def format_documents(documents: list[Document]) -> str:
    formatted_sections: list[str] = []

    for document_number, document in enumerate(documents, start=1):
        document_name = document.metadata.get("document_name", "document")
        chunk_index = document.metadata.get("chunk_index", "unknown")
        formatted_sections.append(
            f"[Source {document_number} | document_name={document_name} | "
            f"chunk_index={chunk_index}]\n{document.page_content}"
        )

    return "\n\n".join(formatted_sections)
