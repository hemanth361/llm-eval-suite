"""TF-IDF retriever over the help-centre corpus. Pure Python, deterministic."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .text import content_tokens

DATA_DIR = Path(__file__).parent / "data"


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Hit:
    doc: Doc
    score: float


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_corpus(path: Path | None = None) -> list[Doc]:
    return [Doc(**row) for row in load_jsonl(path or DATA_DIR / "corpus.jsonl")]


class Retriever:
    def __init__(self, docs: list[Doc]):
        self.docs = docs
        tokenised = [content_tokens(f"{d.title} {d.text}") for d in docs]
        df = Counter(t for toks in tokenised for t in set(toks))
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}
        self._vectors = [self._vector(toks) for toks in tokenised]

    def weight(self, token: str) -> float:
        # Unknown tokens are maximally informative: they are what makes a question out of scope.
        return self.idf.get(token, math.log(len(self.docs) + 1) + 1)

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        vec = {t: (1 + math.log(c)) * self.weight(t) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k: int = 3) -> list[Hit]:
        q = self._vector(content_tokens(query))
        scored = [
            Hit(doc, sum(w * dv.get(t, 0.0) for t, w in q.items()))
            for doc, dv in zip(self.docs, self._vectors, strict=True)
        ]
        scored.sort(key=lambda h: (-h.score, h.doc.id))
        return [h for h in scored[:k] if h.score > 0]
