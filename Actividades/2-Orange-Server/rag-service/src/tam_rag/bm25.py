"""Small, dependency-free BM25 for hybrid retrieval."""

from __future__ import annotations

import math
from collections import Counter

from .text import tokenize


class BM25:
    """Okapi BM25 over pre-tokenized documents."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = [tokenize(document) for document in documents]
        self.k1 = k1
        self.b = b
        self.size = len(self.corpus)
        self.doc_len = [len(document) for document in self.corpus]
        self.avgdl = (sum(self.doc_len) / self.size) if self.size else 1.0
        self.freqs = [Counter(document) for document in self.corpus]
        document_frequency: Counter[str] = Counter()
        for document in self.corpus:
            document_frequency.update(set(document))
        self.df = dict(document_frequency)
        self.idf = {
            term: math.log(1 + (self.size - count + 0.5) / (count + 0.5))
            for term, count in document_frequency.items()
        }

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        scores = [0.0] * self.size
        if not terms or not self.size:
            return scores
        for index, frequencies in enumerate(self.freqs):
            length = self.doc_len[index] or 1
            total = 0.0
            for term in terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                idf = self.idf.get(term, 0.0)
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / self.avgdl
                )
                total += idf * (frequency * (self.k1 + 1)) / denominator
            scores[index] = total
        return scores
