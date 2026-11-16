"""Response caches: exact match and embedding similarity."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np


def normalise(q: str) -> str:
    """Lowercase, trim, collapse spaces, drop trailing punctuation."""
    return re.sub(r"\s+", " ", q.lower()).strip().rstrip("?.! ")


@dataclass
class Lookup:
    hit: bool
    value: Any = None
    score: float = 0.0
    key: str | None = None


class ExactCache:
    def __init__(self):
        self._d: dict[str, Any] = {}

    def get(self, query: str) -> Lookup:
        k = normalise(query)
        if k in self._d:
            return Lookup(True, self._d[k], 1.0, k)
        return Lookup(False)

    def put(self, query: str, value: Any) -> None:
        self._d[normalise(query)] = value

    def __len__(self) -> int:
        return len(self._d)


class SemanticCache:
    """Serve a stored answer when the nearest stored query has cosine
    similarity >= threshold. Brute-force search over a numpy matrix; fine up
    to tens of thousands of entries. Larger stores need an ANN index."""

    def __init__(self, embedder, threshold: float = 0.85):
        self.embedder = embedder
        self.threshold = threshold
        self._keys: list[str] = []
        self._vals: list[Any] = []
        self._mat: np.ndarray | None = None

    def put(self, query: str, value: Any, vec: np.ndarray | None = None) -> None:
        v = self.embedder.encode([query])[0] if vec is None else vec
        self._keys.append(query)
        self._vals.append(value)
        self._mat = v[None, :] if self._mat is None else np.vstack([self._mat, v])

    def nearest(self, query: str, vec: np.ndarray | None = None) -> tuple[int, float]:
        if self._mat is None:
            return -1, 0.0
        v = self.embedder.encode([query])[0] if vec is None else vec
        sims = self._mat @ v
        i = int(np.argmax(sims))
        return i, float(sims[i])

    def get(self, query: str, vec: np.ndarray | None = None) -> Lookup:
        i, s = self.nearest(query, vec)
        if i >= 0 and s >= self.threshold:
            return Lookup(True, self._vals[i], s, self._keys[i])
        return Lookup(False, score=s)

    def __len__(self) -> int:
        return len(self._keys)
