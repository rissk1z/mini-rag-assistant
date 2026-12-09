from __future__ import annotations

import io
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile

from mini_rag.chunker import split_into_chunks
from mini_rag.config import Settings
from mini_rag.generator import (
    REFUSAL_MESSAGE,
    AnswerGeneratorProtocol,
    MockRAGGenerator,
    OpenAICompatibleRAGGenerator,
)
from mini_rag.models import (
    AskRequest,
    AskResponse,
    Citation,
    DocumentIn,
    DocumentSummary,
    IngestResponse,
)
from mini_rag.store import SQLiteRAGStore


def _extract_uploaded_text(filename: str, raw_bytes: bytes) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]
        except ImportError as exc:
            raise HTTPException(
                status_code=400,
                detail="PDF support requires installing optional extra: pip install '.[pdf]'",
            ) from exc
        reader = PdfReader(io.BytesIO(raw_bytes))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages).strip()
    return raw_bytes.decode("utf-8", errors="replace").strip()


def create_app(
    settings: Optional[Settings] = None,
    store: Optional[SQLiteRAGStore] = None,
    generator: Optional[AnswerGeneratorProtocol] = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    rag_store = store or SQLiteRAGStore(cfg.db_path)

    gen: AnswerGeneratorProtocol
    if generator is not None:
        gen = generator
    elif cfg.use_mock_llm or not cfg.llm_api_key:
        gen = MockRAGGenerator()
    else:
        gen = OpenAICompatibleRAGGenerator(
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key,
            model=cfg.llm_model,
            timeout_seconds=cfg.llm_timeout_seconds,
        )

    app = FastAPI(
        title="Mini-RAG Assistant API",
        version="0.1.0",
        description="Grounded Q&A over Markdown/Text/PDF documents with inline citations and refusal guardrails.",
    )

    @app.get("/health")
    async def health() -> Dict[str, object]:
        return {
            "status": "ok",
            "mode": "mock" if isinstance(gen, MockRAGGenerator) else "llm",
            "model": cfg.llm_model,
        }

    @app.post("/documents", response_model=IngestResponse, status_code=201)
    async def ingest_document(doc: DocumentIn) -> IngestResponse:
        chunks = split_into_chunks(
            doc.content, chunk_size=cfg.chunk_size, overlap=cfg.chunk_overlap
        )
        if not chunks:
            raise HTTPException(status_code=400, detail="Document produced zero chunks")
        count = rag_store.upsert_document(doc.doc_name, chunks)
        return IngestResponse(doc_name=doc.doc_name, chunks_indexed=count)

    @app.post("/documents/upload", response_model=IngestResponse, status_code=201)
    async def upload_document(file: UploadFile = File(...)) -> IngestResponse:
        filename = file.filename or "uploaded.txt"
        raw = await file.read()
        text = _extract_uploaded_text(filename, raw)
        if len(text) < 10:
            raise HTTPException(status_code=400, detail="Uploaded file has too little text")
        chunks = split_into_chunks(text, chunk_size=cfg.chunk_size, overlap=cfg.chunk_overlap)
        count = rag_store.upsert_document(filename, chunks)
        return IngestResponse(doc_name=filename, chunks_indexed=count)

    @app.get("/documents", response_model=List[DocumentSummary])
    async def list_documents() -> List[DocumentSummary]:
        return rag_store.list_documents()

    @app.post("/ask", response_model=AskResponse)
    async def ask_question(req: AskRequest) -> AskResponse:
        top_k = min(req.top_k, cfg.top_k) if req.top_k else cfg.top_k
        chunks = rag_store.search(req.question, top_k=top_k, min_score=cfg.min_score)
        if not chunks:
            return AskResponse(answer=REFUSAL_MESSAGE, grounded=False, citations=[])

        answer = await gen.generate(req.question, chunks)
        citations = [
            Citation(
                doc_name=c.doc_name,
                chunk_index=c.chunk_index,
                score=c.score,
                excerpt=c.text[:240],
            )
            for c in chunks
        ]
        grounded = answer.strip() != REFUSAL_MESSAGE
        return AskResponse(answer=answer, grounded=grounded, citations=citations)

    return app


app = create_app()
