from __future__ import annotations

import sys
from pathlib import Path

from langchain_chroma import Chroma

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.rag_app.indexing import get_embeddings
    from src.rag_app.settings import CHROMA_COLLECTION_NAME, CHROMA_DIR
else:
    from .indexing import get_embeddings
    from .settings import CHROMA_COLLECTION_NAME, CHROMA_DIR


def load_vector_store() -> Chroma:
    if not CHROMA_DIR.exists():
        raise FileNotFoundError(
            f"Chroma directory not found: {CHROMA_DIR.resolve()}. Run indexing first."
        )

    return Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )


def get_retriever(k: int = 5):
    vector_store = load_vector_store()
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def _build_snippet(text: str, max_length: int = 180) -> str:
    compact_text = " ".join(text.split())

    if len(compact_text) <= max_length:
        return compact_text

    return compact_text[:max_length] + "..."


if __name__ == "__main__":
    sample_query = "What does the NimbusNote billing policy say about refunds?"

    print("Loading retriever...")
    print(f"Using Chroma data from: {CHROMA_DIR.resolve()}")

    retriever = get_retriever(k=5)
    retrieved_documents = retriever.invoke(sample_query)

    print(f"Sample query: {sample_query}")
    print(f"Retrieved {len(retrieved_documents)} documents.")

    for document_number, document in enumerate(retrieved_documents, start=1):
        print(f"Document {document_number} metadata: {document.metadata}")
        print(
            f"Document {document_number} snippet: "
            f"{_build_snippet(document.page_content)}"
        )
