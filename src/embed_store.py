"""Embedding + FAISS index creation for offline retrieval."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class ChunkRecord:
    id: str
    text: str
    source: str
    section: str | None = None


def load_chunks(chunks_path: Path) -> list[ChunkRecord]:
    rows: list[ChunkRecord] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            rows.append(ChunkRecord(**data))
    return rows


def save_metadata(records: list[ChunkRecord], metadata_path: Path) -> None:
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump([r.__dict__ for r in records], f, ensure_ascii=False, indent=2)


def build_index(
    chunks_path: Path,
    index_path: Path,
    metadata_path: Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> int:
    records = load_chunks(chunks_path)
    if not records:
        raise ValueError("No chunks found. Run preprocessing first.")

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        [r.text for r in records],
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.asarray(embeddings, dtype=np.float32))

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    save_metadata(records, metadata_path)
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index from chunks")
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/chunks/chunks.jsonl"),
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=Path("embeddings/faiss_index/index.faiss"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("embeddings/faiss_index/metadata.json"),
    )
    parser.add_argument(
        "--model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    args = parser.parse_args()

    total = build_index(args.chunks, args.index, args.metadata, args.model)
    print(f"Indexed {total} chunks")


if __name__ == "__main__":
    main()
