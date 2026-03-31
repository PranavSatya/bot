"""Retrieval engine for semantic search over GRIET chunks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer


@dataclass
class RetrievedChunk:
    id: str
    text: str
    source: str
    section: str | None
    score: float


class FaissRetriever:
    def __init__(
        self,
        index_path: Path = Path("embeddings/faiss_index/index.faiss"),
        metadata_path: Path = Path("embeddings/faiss_index/metadata.json"),
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        if not index_path.exists():
            raise FileNotFoundError(f"Missing FAISS index: {index_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing metadata file: {metadata_path}")

        self.index = faiss.read_index(str(index_path))
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.model = SentenceTransformer(model_name)

    def search(self, question: str, top_k: int = 5) -> list[RetrievedChunk]:
        query_vec = self.model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        scores, indices = self.index.search(query_vec, top_k)

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            row = self.metadata[idx]
            results.append(
                RetrievedChunk(
                    id=row["id"],
                    text=row["text"],
                    source=row["source"],
                    section=row.get("section"),
                    score=float(score),
                )
            )
        return results
