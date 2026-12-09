from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class DocumentIn(BaseModel):
    doc_name: str = Field(min_length=1, max_length=160, examples=["company_faq.md"])
    content: str = Field(min_length=10, max_length=200_000)


class IngestResponse(BaseModel):
    doc_name: str
    chunks_indexed: int


class DocumentSummary(BaseModel):
    doc_name: str
    chunks: int


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000, examples=["Какой график работы и есть ли удалёнка?"])
    top_k: int = Field(default=4, ge=1, le=10)


class Citation(BaseModel):
    doc_name: str
    chunk_index: int
    score: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    citations: List[Citation] = Field(default_factory=list)
