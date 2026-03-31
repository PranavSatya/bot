"""Deterministic answer generation from retrieved chunks."""

from __future__ import annotations

import re
from collections import Counter

from src.retriever import RetrievedChunk

STOPWORDS = {
    "the",
    "is",
    "a",
    "an",
    "for",
    "to",
    "in",
    "of",
    "on",
    "and",
    "or",
    "what",
    "how",
    "when",
    "where",
    "who",
    "does",
    "do",
    "are",
    "at",
}


def _keywords(question: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", question.lower())
    return {t for t in tokens if t not in STOPWORDS and len(t) > 2}


def _sentence_score(sentence: str, kws: set[str]) -> int:
    sent_tokens = re.findall(r"[a-zA-Z0-9]+", sentence.lower())
    count = Counter(sent_tokens)
    return sum(count[k] for k in kws)


def generate_answer(question: str, retrieved: list[RetrievedChunk]) -> dict:
    """Return an extractive answer and supporting citations."""
    if not retrieved:
        return {
            "answer": "I couldn't find an answer in the GRIET website content.",
            "sources": [],
            "confidence": 0.0,
        }

    kws = _keywords(question)
    best_sentence = ""
    best_score = -1
    best_source = retrieved[0]

    for chunk in retrieved:
        sentences = re.split(r"(?<=[.!?])\s+", chunk.text)
        for sentence in sentences:
            score = _sentence_score(sentence, kws)
            if score > best_score:
                best_score = score
                best_sentence = sentence.strip()
                best_source = chunk

    if not best_sentence:
        best_sentence = retrieved[0].text

    sources = [
        {
            "source": c.source,
            "section": c.section,
            "score": round(c.score, 4),
            "chunk_id": c.id,
        }
        for c in retrieved[:3]
    ]
    confidence = max(0.0, min(1.0, (retrieved[0].score + 1) / 2))

    return {
        "answer": best_sentence,
        "sources": sources,
        "confidence": round(confidence, 4),
        "primary_source": {
            "source": best_source.source,
            "section": best_source.section,
            "chunk_id": best_source.id,
        },
    }
