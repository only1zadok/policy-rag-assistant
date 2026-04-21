# Policy RAG Assistant

A hands-on Retrieval-Augmented Generation (RAG) project built with Python, LangChain, OpenAI, and ChromaDB.

This repository shows how to build a simple but complete policy-question answering assistant on top of your own document data. The app takes a local text document such as `policy.txt`, breaks it into chunks, converts those chunks into embeddings, stores them in a persistent local Chroma vector database, and then uses retrieval to give the language model only the most relevant context for each question.

The result is a system that can answer questions about a policy document in a way that is much more grounded than a plain prompt-to-model workflow. Instead of asking the model to rely on its general training alone, the app first searches your indexed document and then answers from the retrieved policy content.

This project is useful if you want to:

- learn the core RAG pipeline step by step
- understand how chunking, embeddings, retrieval, and prompting fit together
- compare grounded answers against direct LLM answers
- run a local demo with a browser UI and streaming responses
- use a small codebase as a starter template for future document assistants

The repository includes:

- a terminal-based RAG app
- a terminal-based direct LLM app with no retrieval
- a temporary FastAPI + chat-style frontend for demo purposes
- a grounded-vs-direct comparison flow so you can show why retrieval matters

## Project Overview

At a practical level, this project is a policy support assistant. A user asks a natural-language question such as:

- "What does the policy say about refunds?"
- "What happens after a failed payment?"
- "Is this charge refundable after 30 days?"

The system then:

1. searches the indexed policy chunks for the most relevant passages
2. builds a prompt from those retrieved passages
3. asks the model to answer from that supplied context
4. returns both the answer and the source chunks used

That makes the app a good teaching project for understanding retrieval-first AI systems, and also a useful demo for showing the difference between:

- a grounded RAG answer tied to your own document
- a direct model answer that does not use retrieval

## Key Features

- Persistent local Chroma vector store so you do not have to re-embed on every run
- Configurable chunking with overlap for better retrieval continuity
- Dedicated retriever module separated from the answer generation module
- Strict prompt-based grounding for the RAG answer path
- Direct non-RAG comparison mode for demos and testing
- FastAPI endpoints for grounded and direct modes
- Streaming browser demo with separate conversation histories per mode
- Simple architecture that is easy to read, explain, and extend

## What This Project Does

At a high level, the app works like this:

1. Load a local text document such as `policy.txt`
2. Split that document into overlapping chunks
3. Convert those chunks into embeddings
4. Store the embeddings and chunk metadata in a local persistent Chroma database
5. When a question comes in, retrieve the most relevant chunks
6. Send only those chunks to the LLM as context
7. Return an answer grounded in the retrieved policy text

The goal is to answer policy questions using your own source document instead of relying only on the model's general knowledge.

## Why There Are Two Answer Modes

This repo intentionally includes two modes:

- `Grounded RAG`
  Uses retrieval first, then answers from retrieved policy context
- `Direct LLM`
  Sends the question straight to the model with no retrieval

This makes it easy to demonstrate the value of RAG:

- grounded mode should reflect the indexed source document
- direct mode may answer from general model knowledge instead

## Tech Stack

- Python
- LangChain
- LangChain OpenAI
- LangChain Chroma
- OpenAI API
- ChromaDB
- FastAPI
- Uvicorn

## Project Structure

```text
RAG1/
├── .gitignore
├── policy.txt
├── readme.md
├── requirements.txt
├── data/
│   └── chroma/
│       ├── chroma.sqlite3
│       └── <chroma index files>
└── src/
    ├── __init__.py
    └── rag_app/
        ├── __init__.py
        ├── demo_api.py
        ├── demo_frontend/
        │   └── index.html
        ├── indexing.py
        ├── ingestion.py
        ├── main.py
        ├── main_direct.py
        ├── qa_chain.py
        ├── retriever.py
        └── settings.py
```

## Core Files Explained

### `src/rag_app/settings.py`

Central configuration for the app.

This file defines:

- where the source policy file lives
- where Chroma is stored on disk
- the embedding model
- the chat model
- chunk size and chunk overlap

Current important values:

- `EMBEDDING_MODEL = "text-embedding-3-small"`
- `CHAT_MODEL = "gpt-4o-mini"`
- `CHUNK_SIZE = 1000`
- `CHUNK_OVERLAP = 200`

### `src/rag_app/ingestion.py`

Handles document loading and chunking.

Responsibilities:

- load a local `.txt` file into a LangChain `Document`
- create a `RecursiveCharacterTextSplitter`
- split the document into chunks
- add chunk metadata such as `chunk_index`

This is the Phase 2 part of the pipeline.

### `src/rag_app/indexing.py`

Builds the vector store.

Responsibilities:

- load the chunked policy documents from ingestion
- initialize OpenAI embeddings
- create stable chunk IDs like `policy.txt:0`
- create or rebuild the local Chroma index
- persist everything under `data/chroma/`

This is the Phase 3 part of the pipeline.

Important behavior:

- running the indexing module directly rebuilds the Chroma index from scratch
- that means the old local index is deleted and recreated

### `src/rag_app/retriever.py`

Loads the persisted Chroma database and exposes a retriever.

Responsibilities:

- load the existing Chroma store from disk
- reuse the same embedding setup used during indexing
- return a retriever configured for similarity search

This is the Phase 4 part of the pipeline.

### `src/rag_app/qa_chain.py`

Defines the grounded question-answering logic.

Responsibilities:

- initialize the OpenAI chat model
- define the prompt template
- format retrieved documents into prompt context
- run the final answer generation chain

This is the Phase 5 part of the pipeline.

### `src/rag_app/main.py`

Terminal-based grounded RAG application.

This is the main CLI entry point for the real RAG flow.

It:

- validates startup requirements
- accepts user questions in a loop
- retrieves relevant chunks
- generates a grounded answer
- prints the answer plus compact source lines

### `src/rag_app/main_direct.py`

Terminal-based non-grounded comparison mode.

This file sends user questions directly to the model with no retrieval layer.

Use it when you want to compare:

- RAG answer quality
- direct model answer quality
- source-grounded behavior vs non-grounded behavior

### `src/rag_app/demo_api.py`

Temporary FastAPI layer for demoing the app in the browser.

It exposes:

- grounded API endpoints
- direct API endpoints
- streaming endpoints for both modes
- the temporary demo frontend

This file is intentionally separated from the core RAG pipeline so it can be removed later with minimal impact.

### `src/rag_app/demo_frontend/index.html`

Temporary single-page chat UI for demoing the RAG system.

Features include:

- chat-style interface
- grounded/direct mode switching
- independent chat history per mode
- per-mode clear chat behavior
- streaming answers
- source display for grounded mode

## How The Data Flows

Here is the full grounded flow from question to answer:

1. User asks a question
2. `retriever.py` embeds the query and searches Chroma
3. Chroma returns the top matching chunks
4. `qa_chain.py` formats those chunks into context
5. the prompt tells the LLM to answer from that context
6. the answer is returned with supporting sources

So the order is:

`question -> retrieval -> prompt context -> LLM answer`

That retrieval-before-generation order is the core idea behind RAG.

## Local Setup

### 1. Create and activate a virtual environment

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 3. Create your `.env` file

Create a file named `.env` in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### 4. Make sure your source document exists

The app currently looks for:

- `data/raw/policy.txt`, or
- root-level `policy.txt` as a fallback

In this repo, `policy.txt` is already present at the root.

## How To Build The Vector Database

Before retrieval can work, you need to build the Chroma index.

Run:

```bash
.venv/bin/python -m src.rag_app.indexing
```

What this does:

- loads `policy.txt`
- splits it into chunks
- embeds the chunks
- rebuilds the local Chroma DB under `data/chroma/`

Expected output looks like:

```text
Starting indexing...
This run rebuilds the local Chroma index from scratch.
Stored 12 chunks in Chroma.
Collection name: policy_chunks
Chroma data saved to: /.../data/chroma
```

## How To Run The Terminal Apps

### Grounded RAG terminal app

```bash
.venv/bin/python -m src.rag_app.main
```

This is the real RAG version.

Use it when you want:

- grounded answers
- retrieved supporting chunks
- simple terminal testing

### Direct LLM terminal app

```bash
.venv/bin/python -m src.rag_app.main_direct
```

This bypasses retrieval and sends the question directly to the model.

Use it when you want:

- a comparison baseline
- a demo of why grounding matters

## How To Run The FastAPI Demo

### Start the server

```bash
.venv/bin/uvicorn src.rag_app.demo_api:app --host 127.0.0.1 --port 8000
```

### Start with auto-reload during development

```bash
.venv/bin/uvicorn src.rag_app.demo_api:app --host 127.0.0.1 --port 8000 --reload
```

### Open the app

```text
http://127.0.0.1:8000
```

### Health check

```bash
curl http://127.0.0.1:8000/health
```

### Stop the server

In the terminal where it is running:

```bash
Ctrl + C
```

If the port is already in use:

```bash
lsof -n -P -iTCP:8000 -sTCP:LISTEN
kill <PID>
```

## API Endpoints

### Grounded endpoints

- `POST /api/ask`
- `POST /api/ask/stream`

These use:

- retrieval
- Chroma
- source-grounded context

### Direct endpoints

- `POST /api/direct/ask`
- `POST /api/direct/ask/stream`

These do not use retrieval.

They send the question straight to the model.

## How To Demo Grounding

A simple demo flow:

1. Run indexing against `policy.txt`
2. Start the FastAPI demo
3. Ask a question in `Grounded RAG`
4. Look at the source cards shown for the answer
5. Ask the same question in `Direct LLM`
6. Compare the differences

This is especially useful when:

- the policy contains very specific rules
- the direct model might answer from general knowledge
- you want to show that the grounded answer is tied to retrieved source text

## How To Inspect The Chroma Database

Chroma persists under:

`data/chroma/`

The most human-readable file is:

`data/chroma/chroma.sqlite3`

You can inspect it with **DB Browser for SQLite**.

Important note:

- `chroma.sqlite3` is the readable SQLite layer
- the `.bin` files are Chroma’s internal vector index files and are not meant for direct reading

You can also inspect chunks from Python:

```bash
.venv/bin/python - <<'PY'
from src.rag_app.retriever import load_vector_store

data = load_vector_store().get(include=["documents", "metadatas"])

for i, (chunk_id, doc, meta) in enumerate(
    zip(data["ids"], data["documents"], data["metadatas"]), start=1
):
    print(f"\nChunk {i}: {chunk_id}")
    print(f"Metadata: {meta}")
    print(f"Text: {doc[:400]}")
PY
```

## Common Errors And Fixes

### `OPENAI_API_KEY is missing`

Cause:

- `.env` is missing
- the key is not set correctly

Fix:

- add `OPENAI_API_KEY` to `.env`

### `Source document not found`

Cause:

- `policy.txt` is missing

Fix:

- restore the file
- rerun indexing

### `Chroma index not found`

Cause:

- indexing has not been run yet

Fix:

```bash
.venv/bin/python -m src.rag_app.indexing
```

### Port `8000` already in use

Fix:

```bash
lsof -n -P -iTCP:8000 -sTCP:LISTEN
kill <PID>
```

## Current Model Settings

At the time of writing, the app uses:

- chat model: `gpt-4o-mini`
- embedding model: `text-embedding-3-small`

These values live in `src/rag_app/settings.py`.

## Important Notes

- the demo frontend is temporary and isolated from the core RAG pipeline
- `data/chroma/` is ignored in git and can be rebuilt locally
- `.env` is ignored in git and should never be committed
- `policy.txt` is currently committed as sample source content

## Suggested Next Improvements

If you continue building this project, strong next steps would be:

- improve the prompt and fallback behavior
- add tests for chunking, retrieval, and prompt formatting
- add a script to inspect chunks in a friendlier way
- add a proper API client layer for the frontend
- replace the temporary demo frontend with a more durable UI
- improve repo hygiene with a fuller `README`, screenshots, and sample prompts

## License / Usage

This project is currently a personal learning and demo repository. Add a license if you want to make reuse terms explicit.
