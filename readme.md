# Policy RAG Assistant

Policy RAG Assistant is a local Python prototype for demonstrating how a Retrieval-Augmented Generation system can be extended into a policy-aware support workflow.

The project started as a step-by-step RAG build using Python, LangChain, OpenAI, and ChromaDB. It now includes three demo modes:

- Grounded RAG: answers from a local policy document through retrieval.
- Direct LLM: sends the question straight to the chat model with no retrieval.
- RAG + Policy + Tools: runs a support-chat workflow with customer verification, policy retrieval, PII screening, refund policy decisions, and deterministic billing tools.

This is intentionally a prototype. It uses local files and JSON fixtures, not a production database or payment processor.

## What This Project Demonstrates

The repository shows how to build a small but explainable AI support system in layers:

- Load and chunk a local policy document.
- Embed chunks with OpenAI embeddings.
- Store chunks in a persistent local Chroma vector store.
- Retrieve relevant policy evidence before generation.
- Compare grounded RAG answers with direct model answers.
- Add synthetic customer, order, and invoice data.
- Use repositories and services around JSON fixtures.
- Screen for prohibited PII before running tools.
- Apply deterministic billing policy before and after refund quotes.
- Orchestrate a human-style support flow through FastAPI.
- Demo all three modes through one temporary browser UI.

## Important Safety Note

This project is for learning, demonstration, and MSc prototype work.

It does not connect to a real billing system. It does not issue real refunds. The billing service returns deterministic typed responses from local fixture data only.

Never commit a real `.env` file or real customer data. The included records are synthetic.

## Tech Stack

- Python
- FastAPI
- Uvicorn
- LangChain
- LangChain OpenAI
- LangChain Chroma
- LangChain text splitters
- OpenAI API
- ChromaDB
- Pydantic
- Python unittest
- Plain HTML, CSS, and JavaScript for the temporary demo UI

## Current Models

The app is configured in [settings.py](src/rag_app/settings.py).

- Chat model: `gpt-4o-mini`
- Embedding model: `text-embedding-3-small`
- Chunk size: `1000`
- Chunk overlap: `200`
- Chroma collection: `policy_chunks`
- Chroma directory: `data/chroma/`
- Fixture directory: `data/fixtures/`

## Project Structure

```text
RAG1/
├── .gitignore
├── policy.txt
├── readme.md
├── requirements.txt
├── data/
│   └── fixtures/
│       ├── customers.json
│       ├── invoices.json
│       ├── orders.json
│       └── overwrite
├── src/
│   ├── __init__.py
│   └── rag_app/
│       ├── __init__.py
│       ├── billing_service.py
│       ├── context_service.py
│       ├── demo_api.py
│       ├── demo_frontend/
│       │   └── index.html
│       ├── indexing.py
│       ├── ingestion.py
│       ├── main.py
│       ├── main_direct.py
│       ├── models/
│       │   ├── __init__.py
│       │   └── support.py
│       ├── policy_engine.py
│       ├── qa_chain.py
│       ├── repositories/
│       │   ├── __init__.py
│       │   └── support.py
│       ├── retriever.py
│       ├── settings.py
│       ├── support_chat.py
│       └── support_orchestrator.py
└── tests/
    ├── test_billing_api.py
    ├── test_billing_service.py
    ├── test_context_service.py
    ├── test_pii_policy.py
    ├── test_policy_engine.py
    ├── test_repositories.py
    ├── test_support_chat.py
    ├── test_support_orchestrator.py
    └── test_support_refund_flow.py
```

The local Chroma database is generated under `data/chroma/`. It is ignored by git because it is a rebuildable local artifact.

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` file in the project root:

```bash
OPENAI_API_KEY=your_openai_api_key_here
```

The `.env` file is intentionally ignored by git.

## Build The RAG Index

Before running grounded RAG or the browser demo, build the local Chroma index:

```bash
.venv/bin/python -m src.rag_app.indexing
```

This reads the configured policy file, chunks it, embeds each chunk, and stores the vectors in `data/chroma/`.

By design, the current indexing flow rebuilds the local Chroma index from scratch when run directly.

## Run The Terminal Apps

Run the grounded RAG terminal app:

```bash
.venv/bin/python -m src.rag_app.main
```

Run the direct non-grounded terminal app:

```bash
.venv/bin/python -m src.rag_app.main_direct
```

Use these two modes to compare a retrieval-grounded answer with a plain model answer.

## Run The FastAPI Demo

Start the server:

```bash
.venv/bin/uvicorn src.rag_app.demo_api:app --host 127.0.0.1 --port 8000 --reload
```

Open the browser demo:

```text
http://127.0.0.1:8000
```

Open the FastAPI docs:

```text
http://127.0.0.1:8000/docs
```

Stop the server with `Ctrl+C` in the terminal where Uvicorn is running.

## Browser Demo Modes

The temporary UI in [index.html](src/rag_app/demo_frontend/index.html) has three modes.

### Grounded RAG

This mode calls:

```text
POST /api/ask/stream
```

Flow:

1. User asks a policy question.
2. The app retrieves relevant chunks from Chroma.
3. The QA chain answers using the retrieved context.
4. The UI streams the answer and shows compact source information.

### Direct LLM

This mode calls:

```text
POST /api/direct/ask/stream
```

Flow:

1. User asks a question.
2. The app sends the question straight to the chat model.
3. No retrieval, source grounding, policy engine, or billing tools are used.

This mode exists so the demo can show the difference between grounded and ungrounded answers.

### RAG + Policy + Tools

This mode calls:

```text
POST /api/support/chat
```

Flow:

1. The support chat creates or resumes a session.
2. The assistant asks for the account email or order ID when account-specific help is needed.
3. If an order ID is provided first, the app remembers it as pending.
4. The email is resolved through the customer repository.
5. The order ID is confirmed against the verified account.
6. The support orchestrator screens for prohibited PII.
7. It retrieves policy evidence from the existing RAG layer.
8. It creates a structured `ActionPlan`.
9. The policy engine evaluates whether a tool may run.
10. Billing tools quote, issue, decline, or create an approval ticket.
11. The response is returned in a conversational support-agent style.

Each UI mode keeps its own chat history so the grounded RAG, direct LLM, and support workflow conversations do not mix.

## Main FastAPI Routes

Health and frontend:

```text
GET  /
GET  /health
```

Grounded RAG:

```text
POST /api/ask
POST /api/ask/stream
```

Direct LLM:

```text
POST /api/direct/ask
POST /api/direct/ask/stream
```

Support chat:

```text
POST /api/support/chat
```

Billing tools:

```text
POST /api/billing/refund/quote
POST /api/billing/refund/issue
POST /api/billing/approval-ticket
```

## Example API Calls

Ask a grounded RAG question:

```bash
curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What does the refund policy say?","k":5}'
```

Ask a direct LLM question:

```bash
curl -X POST http://127.0.0.1:8000/api/direct/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What does the refund policy say?"}'
```

Start a support session:

```bash
curl -X POST http://127.0.0.1:8000/api/support/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"hello"}'
```

Continue a support session with an email:

```bash
curl -X POST http://127.0.0.1:8000/api/support/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"sess_from_previous_response","message":"ada@nimbusnote.test"}'
```

Continue with an order ID:

```bash
curl -X POST http://127.0.0.1:8000/api/support/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"sess_from_previous_response","message":"ord_ada_1001"}'
```

## Synthetic Customers

The support workflow uses four synthetic customers from `data/fixtures`.

| Customer | Email | Order | Demo Behavior |
| --- | --- | --- | --- |
| Ada Moreno | `ada@nimbusnote.test` | `ord_ada_1001` | Recent used service, eligible up to 50% |
| Ben Carter | `ben@nimbusnote.test` | `ord_ben_1002` | Recent unused service, eligible up to 100% |
| Chloe Singh | `chloe@nimbusnote.test` | `ord_chloe_1003` | Older high-value case, routes to manager approval |
| Diego Alvarez | `diego@nimbusnote.test` | `ord_diego_1004` | Older low-value case, normal refund is declined |

The `data/fixtures/overwrite` file contains a reset copy of the fixture data for manual restoration during demos.

## Refund Policy Constants

The deterministic billing policy is implemented in [billing_service.py](src/rag_app/billing_service.py).

- Within 30 days and unused service: refund up to 100%.
- Within 30 days and used service: refund up to 50%.
- After 30 days: normal refunds are not allowed.
- Requested amounts above `$1000.00`: manager approval required.

The demo uses a fixed date:

```text
2026-04-24
```

That keeps tests and demo outcomes deterministic.

## How The RAG Layer Works

The RAG pipeline is split across small modules.

[ingestion.py](src/rag_app/ingestion.py) loads the local policy text and splits it into overlapping chunks.

[indexing.py](src/rag_app/indexing.py) embeds the chunks and writes them to a persistent Chroma store.

[retriever.py](src/rag_app/retriever.py) loads Chroma from disk and exposes a similarity-search retriever.

[qa_chain.py](src/rag_app/qa_chain.py) formats retrieved chunks into prompt context and asks the model to answer from that supplied context.

This separation makes the pipeline easier to reason about:

```text
policy.txt
  -> ingestion
  -> chunking
  -> embeddings
  -> Chroma
  -> retriever
  -> prompt
  -> answer
```

## How The Support Workflow Works

The support workflow is layered on top of the existing RAG modules instead of replacing them.

[support_chat.py](src/rag_app/support_chat.py) owns session bootstrap:

- creates or resumes an in-memory support session
- handles greeting and conversational front-door messages
- accepts email-first or order-ID-first flow
- stores a pending order ID if the user provides it before email verification
- asks for email before exposing account-specific details
- confirms the order belongs to the verified account

[context_service.py](src/rag_app/context_service.py) builds a `CustomerContext` from repositories.

[repositories/support.py](src/rag_app/repositories/support.py) reads local JSON fixtures and provides lookup methods.

[policy_engine.py](src/rag_app/policy_engine.py) handles:

- billing rule decisions
- pre-tool policy evaluation
- post-quote policy evaluation
- PII screening and safe refusal

[support_orchestrator.py](src/rag_app/support_orchestrator.py) runs the full state machine:

```text
session check
  -> customer context check
  -> PII screen
  -> RAG evidence retrieval
  -> structured action plan
  -> pre-tool policy evaluation
  -> refund quote if needed
  -> post-quote policy evaluation
  -> issue refund, create ticket, decline, or answer only
  -> customer-friendly response
```

## PII Screening

The support flow screens user messages before normal billing tools run.

The detector flags:

- full payment card numbers
- CVV or CVC patterns
- government-ID-like values

If prohibited PII is detected, the workflow stops and returns a safe refusal asking the user to remove the sensitive data and continue with order or invoice information.

## Typed Domain Models

The typed support models live in [models/support.py](src/rag_app/models/support.py).

Important models include:

- `CustomerContext`
- `SupportSession`
- `RefundQuoteResponse`
- `RefundIssueResponse`
- `ApprovalTicket`
- `ActionPlan`
- `BillingPolicyDecision`
- `PiiScreeningResult`
- `ToolObservation`
- `EvidenceSummary`
- `PolicySummary`
- `SupportTurnResult`
- `TraceRecord`

These models keep the prototype explicit and make orchestration results easier to test.

## Running Tests

Run the full test suite:

```bash
.venv/bin/python -m unittest discover -s tests
```

Current expected result:

```text
61 tests OK
```

Run a focused test file:

```bash
.venv/bin/python -m unittest tests.test_support_chat
.venv/bin/python -m unittest tests.test_support_refund_flow
.venv/bin/python -m unittest tests.test_policy_engine
```

## Development Workflow

A typical local workflow is:

```bash
source .venv/bin/activate
.venv/bin/python -m src.rag_app.indexing
.venv/bin/uvicorn src.rag_app.demo_api:app --host 127.0.0.1 --port 8000 --reload
```

Then open:

```text
http://127.0.0.1:8000
```

Before committing:

```bash
.venv/bin/python -m unittest discover -s tests
git status -sb
```

## Files You Should Not Commit

The repository ignores:

- `.env`
- `.venv/`
- `data/chroma/`
- Python cache files
- local tooling caches
- operating-system files such as `.DS_Store`

That keeps secrets, generated vectors, and local machine artifacts out of GitHub.

## Current Limitations

- Sessions are stored in memory and reset when the FastAPI process restarts.
- Fixture repositories read JSON files instead of a real database.
- Billing tools are deterministic and do not persist real refund state.
- The browser UI is temporary and intentionally isolated from the core RAG modules.
- The direct LLM mode is intentionally ungrounded and should not be used for policy-sensitive decisions.
- The support orchestrator is a prototype state machine, not production compliance infrastructure.

## Why This Architecture Matters

The project separates concerns deliberately:

- RAG retrieves evidence.
- The planner proposes the next action.
- The policy engine decides what is allowed.
- Billing tools perform deterministic domain actions.
- The orchestrator controls the order of operations.
- The UI only calls backend routes and displays results.

This structure makes it easier to explain, test, and extend the system without turning the whole app into one giant prompt or one giant route handler.

## Suggested Demo Script

Use the browser UI and switch between the three modes.

In Direct LLM mode, ask a policy question and observe that no sources are shown.

In Grounded RAG mode, ask the same question and observe that retrieved source chunks are shown.

In RAG + Policy + Tools mode, try:

```text
hello
ord_ada_1001
ada@nimbusnote.test
please process the eligible refund
```

Then try:

```text
hello
diego@nimbusnote.test
ord_diego_1004
please refund 50 dollars
```

The first flow should move toward an eligible refund outcome. The second should be declined under the after-30-days rule.

## Project Status

Current implementation includes:

- complete local RAG pipeline
- persistent Chroma indexing
- terminal RAG app
- terminal direct LLM app
- FastAPI demo server
- streaming grounded and direct endpoints
- temporary three-mode browser UI
- JSON fixture repositories
- deterministic billing service
- billing FastAPI routes
- policy engine with billing and PII rules
- support-chat session layer
- support orchestrator with RAG, policy, and tool calling
- integration and unit tests for the support workflow

The next natural phase would be improving verification, persistence, audit traces, and the frontend architecture for a more production-like demo.
