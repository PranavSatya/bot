"""FastAPI application for the GRIET offline QA bot."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.answer_generator import generate_answer
from src.retriever import FaissRetriever

app = FastAPI(title="GRIET Offline QA Bot", version="1.1.0")
app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["What courses does GRIET offer?"])
    top_k: int = Field(default=5, ge=1, le=10)


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]
    confidence: float
    primary_source: dict | None = None


class HealthResponse(BaseModel):
    status: str


_retriever: FaissRetriever | None = None


def get_retriever() -> FaissRetriever:
    global _retriever
    if _retriever is None:
        try:
            _retriever = FaissRetriever(
                index_path=Path("embeddings/faiss_index/index.faiss"),
                metadata_path=Path("embeddings/faiss_index/metadata.json"),
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Index not available. Run preprocessing + embed_store before serving API. "
                    f"Details: {exc}"
                ),
            ) from exc
    return _retriever


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse("frontend/index.html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    retriever = get_retriever()
    chunks = retriever.search(request.question, top_k=request.top_k)
    result = generate_answer(request.question, chunks)
    return AskResponse(**result)
