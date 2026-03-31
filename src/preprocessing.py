"""Preprocessing utilities for the GRIET offline QA bot."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable


@dataclass
class TextChunk:
    """A single chunk of text and its metadata."""

    id: str
    text: str
    source: str
    section: str | None = None


def clean_text(raw: str) -> str:
    """Normalize text scraped from web pages."""
    text = raw.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*\|\s*", " | ", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return text.strip()


def _split_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs using explicit section separators if present."""
    sections = re.split(r"\n\s*\n+", text)
    return [s.strip() for s in sections if s.strip()]


def chunk_text(
    text: str,
    source: str,
    section: str | None = None,
    chunk_size_words: int = 180,
    overlap_words: int = 30,
) -> list[TextChunk]:
    """Create overlapping chunks from text.

    The chunk size is word-based for deterministic offline behavior.
    """
    cleaned = clean_text(text)
    words = cleaned.split()
    if not words:
        return []

    chunks: list[TextChunk] = []
    start = 0
    idx = 0

    while start < len(words):
        end = min(start + chunk_size_words, len(words))
        chunk_words = words[start:end]
        chunk_text_value = " ".join(chunk_words)
        chunks.append(
            TextChunk(
                id=f"{source}::{idx}",
                text=chunk_text_value,
                source=source,
                section=section,
            )
        )
        if end == len(words):
            break
        start = max(0, end - overlap_words)
        idx += 1

    return chunks


def parse_source_document(file_path: Path) -> Iterable[TextChunk]:
    """Parse a plaintext website dump into chunks."""
    text = file_path.read_text(encoding="utf-8")

    pattern = re.compile(
        r"=== URL:\s*(?P<url>.*?)\s*===\s*\n"
        r"(?:=== SECTION:\s*(?P<section>.*?)\s*===\s*\n)?"
        r"(?P<body>.*?)(?=\n\s*=== URL:|\Z)",
        flags=re.DOTALL,
    )

    for match in pattern.finditer(text):
        source = match.group("url").strip()
        section = match.group("section").strip() if match.group("section") else None
        body = match.group("body").strip()

        for paragraph in _split_paragraphs(body):
            yield from chunk_text(paragraph, source=source, section=section)


def write_chunks(chunks: Iterable[TextChunk], output_path: Path) -> None:
    """Write chunks as JSONL for downstream indexing."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def build_chunks(input_file: Path, output_file: Path) -> int:
    chunks = list(parse_source_document(input_file))
    write_chunks(chunks, output_file)
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess GRIET website text into chunks")
    parser.add_argument("--input", type=Path, default=Path("data/griet_website.txt"))
    parser.add_argument("--output", type=Path, default=Path("data/chunks/chunks.jsonl"))
    args = parser.parse_args()

    count = build_chunks(args.input, args.output)
    print(f"Generated {count} chunks at {args.output}")


if __name__ == "__main__":
    main()
