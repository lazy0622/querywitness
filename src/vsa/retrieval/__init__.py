"""Small in-memory lexical and dense indexes for QueryWitness."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from math import log1p, sqrt
from typing import Protocol

BM25_K1 = 1.2
BM25_B = 0.75
RRF_K = 60
WORDS = re.compile(r"[A-Za-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+")
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


@dataclass(frozen=True)
class Document:
    doc_id: str
    db_id: str
    kind: str
    text: str
    meta: dict


@dataclass(frozen=True)
class Hit:
    doc: Document
    score: float
    ranks: dict
    scores: dict = field(default_factory=dict, compare=False)


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def tokenize(text):
    tokens = []
    for word in WORDS.findall(unicodedata.normalize("NFKC", text)):
        if word.isascii():
            tokens.extend(part.lower() for part in CAMEL.split(word))
        else:
            tokens.extend(word)
            tokens.extend(word[i:i + 2] for i in range(len(word) - 1))
    return tokens


def unit(vector):
    norm = sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


class Retriever:
    def __init__(self, embedder: Embedder | None = None):
        self.embedder = embedder
        self.docs = {}
        self.words = {}
        self.vectors = {}
        self.query_vectors = {}

    def add(self, docs):
        for doc in docs:
            key = (doc.db_id, doc.kind, doc.doc_id)
            self.docs[key] = doc
            self.words[key] = Counter(tokenize(doc.text))
            self.vectors.pop(key, None)

    def _bm25(self, query, keys):
        terms = set(tokenize(query))
        sizes = {key: self.words[key].total() for key in keys}
        average = sum(sizes.values()) / len(keys)
        if not average:
            return {}
        idf = {}
        for term in sorted(terms):
            frequency = sum(term in self.words[key] for key in keys)
            if frequency:
                idf[term] = log1p((len(keys) - frequency + 0.5) / (frequency + 0.5))
        scores = {}
        for key in keys:
            counts = self.words[key]
            length_factor = BM25_K1 * (1 - BM25_B + BM25_B * sizes[key] / average)
            score = sum(weight * counts[term] * (BM25_K1 + 1) / (counts[term] + length_factor)
                        for term, weight in idf.items() if term in counts)
            if score:
                scores[key] = score
        return scores

    def _dense(self, query, keys):
        from .embedding import LocalEmbedder

        if self.embedder is None:
            self.embedder = LocalEmbedder()
        missing = [key for key in keys if key not in self.vectors]
        if missing:
            vectors = self.embedder.embed([self.docs[key].text for key in missing])
            self.vectors.update((key, unit(vector)) for key, vector in zip(missing, vectors, strict=True))
        if query not in self.query_vectors:
            if len(self.query_vectors) >= 1024:
                self.query_vectors.clear()
            self.query_vectors[query] = unit(self.embedder.embed([query])[0])
        vector = self.query_vectors[query]
        return {key: sum(x * y for x, y in zip(vector, self.vectors[key], strict=True)) for key in keys}

    def search(self, query, *, db_id=None, kinds=None, k=10, mode="hybrid") -> list[Hit]:
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        kinds = {kinds} if isinstance(kinds, str) else None if kinds is None else set(kinds)
        keys = [key for key in self.docs
                if (db_id is None or key[0] == db_id) and (kinds is None or key[1] in kinds)]
        if not keys or k <= 0:
            return []
        scores = {}
        if mode != "dense":
            scores["bm25"] = self._bm25(query, keys)
        if mode != "bm25":
            scores["dense"] = self._dense(query, keys)
        ranks = {}
        for route, values in scores.items():
            for rank, key in enumerate(sorted(values, key=lambda key: (-values[key], key)), 1):
                ranks.setdefault(key, {})[route] = rank
        hits = []
        for key, by_route in ranks.items():
            score = (sum(1 / (RRF_K + rank) for rank in by_route.values())
                     if mode == "hybrid" else scores[mode][key])
            raw_scores = {route: scores[route][key] for route in by_route}
            hits.append((key, Hit(self.docs[key], score, by_route, raw_scores)))
        hits.sort(key=lambda item: (-item[1].score, item[0]))
        return [hit for _, hit in hits[:k]]
