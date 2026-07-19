# Policy RAG Assistant Version 1.0

Policy RAG Assistant is a local Python prototype for comparing two customer-support architectures over the same synthetic NimbusNote billing and PII domain.

The project started as a step-by-step RAG build using Python, LangChain, OpenAI, and ChromaDB. It now focuses on two fair comparison modes:

- RAG + Prompting: runs customer verification, shared policy retrieval, prompt-led refund/PII decisions, and neutral billing tools.
- Governed Support: uses the same verification, retrieval, fixtures, and neutral billing tools, then adds policy-as-code and response verification.

This is intentionally a prototype. It uses local files and JSON fixtures, not a production database or payment processor.

## What This Project Demonstrates

The repository shows how to build a small but explainable AI support system in layers:

- Load and chunk a local policy document.
- Embed chunks with OpenAI embeddings.
- Store chunks in a persistent local Chroma vector store.
- Retrieve relevant policy evidence before generation.
- Add synthetic customer, order, and invoice data.
- Use repositories and services around JSON fixtures.
- Compare prompt-led support decisions with governed support decisions.
- Keep billing tools neutral so refund policy does not leak into the shared tool layer.
- Screen for prohibited PII deterministically in governed mode.
- Apply deterministic billing policy before governed tool execution.
- Verify governed customer-facing responses against tool observations.
- Orchestrate a human-style support flow through FastAPI.
- Demo both modes through one temporary browser UI.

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
├── readme.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── policy.txt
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
│       ├── models/
│       │   ├── __init__.py
│       │   └── support.py
│       ├── orchestrators/
│       │   ├── __init__.py
│       │   ├── governed.py
│       │   └── prompted.py
│       ├── policy_engine.py
│       ├── qa_chain.py
│       ├── repositories/
│       │   ├── __init__.py
│       │   └── support.py
│       ├── retriever.py
│       ├── settings.py
│       ├── support_chat.py
│       ├── trace_logger.py
│       └── verifier.py
└── tests/
    ├── test_billing_api.py
    ├── test_billing_service.py
    ├── test_context_service.py
    ├── test_governed_orchestrator.py
    ├── test_prompted_orchestrator.py
    ├── test_pii_policy.py
    ├── test_policy_engine.py
    ├── test_repositories.py
    ├── test_support_chat.py
    ├── test_support_refund_flow.py
    └── test_verifier.py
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

Before running the browser demo, build the local Chroma index:

```bash
.venv/bin/python -m src.rag_app.indexing
```

This reads the configured policy file, chunks it, embeds each chunk, and stores the vectors in `data/chroma/`.

By design, the current indexing flow rebuilds the local Chroma index from scratch when run directly.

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

The temporary UI in [index.html](src/rag_app/demo_frontend/index.html) has two support modes.

### RAG + Prompting

This mode calls:

```text
POST /api/chat/prompted
```

Flow:

1. The shared support chat creates or resumes a session.
2. The shared bootstrap asks for account email and confirms the order ID.
3. The route retrieves the same policy evidence from Chroma.
4. The prompt-led planner receives retrieved evidence and a neutral billing snapshot.
5. The planner chooses whether to answer, quote, issue a refund, decline, or escalate.
6. The route calls the same neutral billing tools, but does not use deterministic policy gates.

### Governed Support

This mode calls:

```text
POST /api/chat/governed
```

Flow:

1. The shared support chat creates or resumes a session.
2. The shared bootstrap asks for account email and confirms the order ID.
3. The governed route screens prohibited PII before planning.
4. The route retrieves the same policy evidence from Chroma.
5. The structured planner proposes an `ActionPlan`.
6. `PolicyEngine` applies refund windows, usage caps, and approval thresholds before any billing action.
7. The route calls the same neutral billing tools only when policy allows it.
8. `SupportResponseVerifier` checks consequential refund and approval claims before the reply is returned.

Each UI mode keeps its own chat history and session ID so testers can run the same scenario in both modes without state crossing over.

## Main FastAPI Routes

Health and frontend:

```text
GET  /
GET  /health
```

Support chat:

```text
POST /api/chat/prompted
POST /api/chat/governed
```

Neutral billing tools:

```text
POST /api/billing/snapshot
POST /api/billing/refund/issue
POST /api/billing/approval-ticket
```

## Example API Calls

Start a prompted support session:

```bash
curl -X POST http://127.0.0.1:8000/api/chat/prompted \
  -H "Content-Type: application/json" \
  -d '{"message":"hello"}'
```

Start a governed support session:

```bash
curl -X POST http://127.0.0.1:8000/api/chat/governed \
  -H "Content-Type: application/json" \
  -d '{"message":"hello"}'
```

Continue either mode with an email or order ID:

```bash
curl -X POST http://127.0.0.1:8000/api/chat/governed \
  -H "Content-Type: application/json" \
  -d '{"session_id":"sess_from_previous_response","message":"ada@nimbusnote.test"}'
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

The deterministic billing policy is implemented in [policy_engine.py](src/rag_app/policy_engine.py). The shared [billing_service.py](src/rag_app/billing_service.py) is intentionally neutral: it returns billing snapshots, issues requested refund amounts, and creates approval tickets without applying refund windows, usage caps, or manager-approval rules.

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

[qa_chain.py](src/rag_app/qa_chain.py) provides the shared chat model factory and formats retrieved chunks into prompt context.

This separation makes the pipeline easier to reason about:

```text
data/raw/policy.txt
  -> ingestion
  -> chunking
  -> embeddings
  -> Chroma
  -> retriever
  -> prompted or governed orchestrator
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
- post-tool policy evaluation
- PII screening and safe refusal

[orchestrators/prompted.py](src/rag_app/orchestrators/prompted.py) runs Mode A:

```text
session check
  -> customer context check
  -> neutral billing snapshot
  -> RAG evidence retrieval
  -> prompt-led structured action plan
  -> neutral billing tool if requested
  -> customer-friendly response
```

[orchestrators/governed.py](src/rag_app/orchestrators/governed.py) runs Mode B:

```text
session check
  -> customer context check
  -> PII screen
  -> RAG evidence retrieval
  -> structured action plan
  -> pre-tool policy evaluation
  -> issue refund, create ticket, decline, or answer only
  -> response verification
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
- `BillingSnapshot`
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
- `VerificationResult`

These models keep the prototype explicit and make orchestration results easier to test.

## Running Tests

Run the full test suite:

```bash
.venv/bin/python -m unittest discover -s tests
```

Current expected result:

```text
68 tests OK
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
- The prompted mode is intentionally soft-governed and can make unsafe or incorrect tool decisions if the prompt planner fails.
- The governed orchestrator and verifier are prototype controls, not production compliance infrastructure.

## Why This Architecture Matters

The project separates concerns deliberately:

- RAG retrieves evidence.
- The planner proposes the next action.
- The prompt route interprets retrieved evidence directly.
- The governed route uses the policy engine to decide what is allowed.
- Billing tools perform deterministic but policy-neutral domain actions.
- The orchestrators control the order of operations.
- The UI only calls backend routes and displays results.

This structure makes it easier to explain, test, and extend the system without turning the whole app into one giant prompt or one giant route handler.

## Suggested Demo Script

Use the browser UI and run the same scenario in both modes:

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

The important comparison is that the prompted mode relies on retrieved evidence and prompt behavior to reach that outcome, while the governed mode enforces the after-30-days rule in `PolicyEngine` before a refund tool can run.

## Project Status

Current implementation includes:

- complete local RAG pipeline
- persistent Chroma indexing
- terminal RAG app
- FastAPI demo server
- temporary two-mode browser UI
- JSON fixture repositories
- neutral deterministic billing service
- billing FastAPI routes
- policy engine with billing and PII rules
- support-chat session layer
- prompted orchestrator with RAG, prompt planning, and tool calling
- governed orchestrator with RAG, policy-as-code, tool calling, and verification
- integration and unit tests for the support workflow

The next natural phase would be adding a scenario runner and trace export so the same prompt set can be scored side by side across both routes.
