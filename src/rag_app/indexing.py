from __future__ import annotations

import shutil
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

# Support both `python -m src.rag_app.indexing` and direct script execution.
if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.rag_app.ingestion import load_and_chunk_policy
    from src.rag_app.settings import (
        CHROMA_COLLECTION_NAME,
        CHROMA_DIR,
        EMBEDDING_MODEL,
        OPENAI_API_KEY,
    )
else:
    from .ingestion import load_and_chunk_policy
    from .settings import (
        CHROMA_COLLECTION_NAME,
        CHROMA_DIR,
        EMBEDDING_MODEL,
        OPENAI_API_KEY,
    )


def get_embeddings() -> OpenAIEmbeddings:
    """Create the embedding model used for indexing policy chunks."""
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is missing. Add it to your .env file.")

    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=OPENAI_API_KEY,
        # Our ingestion step already keeps chunk sizes small, so we can skip
        # extra local length-check splitting before sending text to OpenAI.
        check_embedding_ctx_length=False,
    )


def reset_persistent_index(persist_directory: Path = CHROMA_DIR) -> None:
    """Remove the existing on-disk Chroma index so the next run rebuilds it."""
    if persist_directory.exists():
        shutil.rmtree(persist_directory)


def build_chunk_ids(chunks: list[Document]) -> list[str]:
    """Create deterministic IDs so each chunk can be traced in the vector store."""
    chunk_ids: list[str] = []

    for chunk in chunks:
        document_name = chunk.metadata.get("document_name", "document")
        chunk_index = chunk.metadata.get("chunk_index", 0)
        # Stable IDs make rebuilds predictable and simplify later debugging.
        chunk_ids.append(f"{document_name}:{chunk_index}")

    return chunk_ids


def build_index(rebuild: bool = True) -> tuple[Chroma, int]:
    """Create or rebuild the persistent Chroma index from chunked policy documents."""
    if rebuild:
        # Rebuilding avoids mixing old embeddings with newly chunked content.
        reset_persistent_index()

    # Ensure the on-disk Chroma folder exists before we try to write into it.
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    # Phase 2 gives us the chunked policy documents; here we assign each chunk
    # a stable ID and prepare the embedding model Chroma will use.
    chunks = load_and_chunk_policy()
    chunk_ids = build_chunk_ids(chunks)
    embeddings = get_embeddings()

    # Open or create the persistent collection that will hold the chunk text,
    # metadata, and vector embeddings on disk.
    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    # This is the key indexing step: Chroma embeds each chunk and stores the
    # resulting vectors together with the original documents and IDs.
    vector_store.add_documents(documents=chunks, ids=chunk_ids)

    return vector_store, len(chunks)


if __name__ == "__main__":
    print("Starting indexing...")
    print("This run rebuilds the local Chroma index from scratch.")

    # Run a simple command-line smoke test and keep both the store handle and
    # the chunk count so this block reads clearly for humans.
    chroma_vector_store, stored_chunk_count = build_index(rebuild=True)

    print(f"Stored {stored_chunk_count} chunks in Chroma.")
    print(f"Collection name: {CHROMA_COLLECTION_NAME}")
    print(f"Chroma data saved to: {CHROMA_DIR.resolve()}")
