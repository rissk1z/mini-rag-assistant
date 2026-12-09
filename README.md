# Mini-RAG Assistant API

Lightweight, grounded **Retrieval-Augmented Generation (RAG)** service built with **FastAPI**, **SQLite (WAL)**, paragraph-aware overlapping chunking, TF-IDF cosine retrieval, inline source citations, and explicit refusal guardrails when the knowledge base lacks an answer.

---

## Architecture

```mermaid
flowchart LR
    DOC["Markdown / TXT / PDF"] --> CHUNK["Overlapping Chunker"]
    CHUNK --> DB["SQLite WAL Index"]
    Q["POST /ask"] --> RET["TF-IDF Cosine Retriever<br/>+ min_score threshold"]
    DB --> RET
    RET -- "below threshold" --> REF["Honest Refusal<br/>(no hallucinations)"]
    RET -- "top-k chunks" --> LLM["OpenAI-compatible LLM<br/>(DeepSeek / OpenRouter / Ollama)"]
    LLM --> ANS["Grounded Answer<br/>+ Citations [doc#chunk]"]
```

### Engineering Highlights
- **Refusal guardrail:** if no retrieved chunk clears `MIN_SCORE`, the API refuses cleanly instead of fabricating an answer.
- **Inline citations & prompt-injection isolation:** retrieved chunks are wrapped in `<retrieved_context>` tags and returned alongside structured `citations` (`doc_name`, `chunk_index`, `score`, `excerpt`).
- **Zero-bloat setup:** pure Python retrieval + SQLite WAL (no heavy local vector DBs or GPU dependencies), plus optional PDF ingestion (`pip install '.[pdf]'`).
- **Provider-agnostic:** works with **DeepSeek**, **OpenRouter**, **Ollama**, or **OpenAI**, and runs offline in mock mode (`USE_MOCK_LLM=true`) for demos and CI.

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
uvicorn mini_rag.api:app --port 8001 --reload
```

Open Swagger UI at `http://localhost:8001/docs`:
1. Upload `sample_docs/company_faq.md` via `POST /documents/upload` (or `POST /documents`).
2. Ask a question via `POST /ask` and inspect grounded citations.

### Docker
```bash
cp .env.example .env
docker compose up --build
```

### Tests
```bash
pytest -v
```
