"""Text embedders.

- MiniLMEmbedder: sentence-transformers all-MiniLM-L6-v2 on CPU (optional).
- HashingEmbedder: word unigrams + bigrams + character trigrams hashed into
  a fixed-size vector, L2-normalised. No model, no network. CI uses this.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an the is are was were be to of in on for and or i my me you your it this that do does can could "
    "would should please how what when where which who with at by from".split()
)


def _h(s: str, dim: int) -> int:
    return int.from_bytes(hashlib.md5(s.encode()).digest()[:4], "little") % dim


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim: int = 2048):
        self.dim = dim

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        words = _WORD.findall(text.lower())
        content = [w for w in words if w not in _STOP]
        for w in content:
            v[_h("w:" + w, self.dim)] += 1.0
            padded = f"#{w}#"
            for i in range(len(padded) - 2):
                v[_h("c:" + padded[i : i + 3], self.dim)] += 0.3
        for a, b in zip(content, content[1:]):
            v[_h(f"b:{a}_{b}", self.dim)] += 0.5
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class MiniLMEmbedder:
    name = "minilm"

    def __init__(self, model_name: str | None = None):
        import os

        from sentence_transformers import SentenceTransformer

        # SERVEPAT_MINILM_PATH lets you point at a local copy of the model
        # (useful behind proxies that break the hub download).
        model_name = model_name or os.environ.get("SERVEPAT_MINILM_PATH", "sentence-transformers/all-MiniLM-L6-v2")

        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=64), dtype=np.float32)


def get_embedder(kind: str = "auto"):
    """kind: 'hashing', 'minilm' or 'auto' (MiniLM if installed, else hashing)."""
    if kind == "hashing":
        return HashingEmbedder()
    if kind in ("minilm", "auto"):
        try:
            return MiniLMEmbedder()
        except Exception:
            if kind == "minilm":
                raise
    return HashingEmbedder()
