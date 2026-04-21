from __future__ import annotations

from pathlib import Path
import sys

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.rag_app.settings import CHUNK_OVERLAP, CHUNK_SIZE, POLICY_FILE_PATH
else:
    from .settings import CHUNK_OVERLAP, CHUNK_SIZE, POLICY_FILE_PATH


def load_text_document(file_path: Path) -> Document:
    """Load a local text file into a LangChain Document."""
    resolved_path = file_path.resolve()

    if not resolved_path.exists():
        raise FileNotFoundError(f"Text file not found: {resolved_path}")

    text = resolved_path.read_text(encoding="utf-8")

    return Document(
        page_content=text,
        metadata={
            "source": str(resolved_path),
            "document_name": resolved_path.name,
        },
    )


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    """Create the chunking strategy used across the ingestion step."""
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )


def split_document(document: Document) -> list[Document]:
    """Split one document into smaller chunks and attach chunk metadata."""
    splitter = get_text_splitter()
    chunks = splitter.split_documents([document])

    for chunk_index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = chunk_index

    return chunks


def load_and_chunk_policy(file_path: Path = POLICY_FILE_PATH) -> list[Document]:
    """Load the policy file and return chunked documents."""
    document = load_text_document(file_path)
    return split_document(document)


def _build_preview(text: str, max_length: int = 200) -> str:
    compact_text = " ".join(text.split())
    return compact_text[:max_length]


if __name__ == "__main__":
    policy_chunks = load_and_chunk_policy()

    print(f"Total chunks: {len(policy_chunks)}")
    print("First 2 chunk metadata objects:")

    for chunk in policy_chunks[:2]:
        print(chunk.metadata)

    if policy_chunks:
        print("First chunk preview:")
        print(_build_preview(policy_chunks[0].page_content))
