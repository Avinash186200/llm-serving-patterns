"""Conversation memory strategies.

Every strategy has the same interface:
    add(role, text)          store one message
    context(query) -> str    the history text that goes into the next prompt

The summariser in SummaryBufferMemory is extractive and deterministic (no
model call), so the benchmark runs offline. A real system would ask a small
model to write the summary; the shape of the trade-off is the same.
"""
from __future__ import annotations

import re

import numpy as np

from .tokens import count_tokens


def _fmt(msgs: list[tuple[str, str]]) -> str:
    return "\n".join(f"{r}: {t}" for r, t in msgs)


class FullHistoryMemory:
    name = "full_history"

    def __init__(self):
        self.msgs: list[tuple[str, str]] = []

    def add(self, role: str, text: str) -> None:
        self.msgs.append((role, text))

    def context(self, query: str = "") -> str:
        return _fmt(self.msgs)


class SlidingWindowMemory(FullHistoryMemory):
    name = "sliding_window"

    def __init__(self, max_messages: int = 12):
        super().__init__()
        self.max_messages = max_messages

    def context(self, query: str = "") -> str:
        return _fmt(self.msgs[-self.max_messages :])


_SENT = re.compile(r"[^.!?]+[.!?]?")


def _score_sentence(s: str) -> int:
    """Heuristic 'is this worth remembering' score for a user sentence."""
    s = s.strip()
    score = 0
    if re.match(r"(my|i|i'm|i am)\b", s, re.I):
        score += 1
    words = s.split()
    if any(w[0].isupper() for w in words[1:] if w) or re.search(r"\d", s):
        score += 1
    return score


class SummaryBufferMemory(FullHistoryMemory):
    """Recent messages verbatim + an extractive summary of older user turns.

    Older user sentences are scored by _score_sentence; the summary keeps
    the highest-scoring ones (newest first on ties) within a token budget.
    """

    name = "summary_buffer"

    def __init__(self, recent_messages: int = 6, summary_budget: int = 60):
        super().__init__()
        self.recent_messages = recent_messages
        self.summary_budget = summary_budget

    def summary(self) -> str:
        older = self.msgs[: -self.recent_messages] if len(self.msgs) > self.recent_messages else []
        cands = []
        for idx, (role, text) in enumerate(older):
            if role != "user":
                continue
            for s in _SENT.findall(text):
                s = s.strip()
                if s and _score_sentence(s) > 0:
                    cands.append((_score_sentence(s), idx, s))
        cands.sort(key=lambda c: (-c[0], -c[1]))
        kept, used = [], 0
        for sc, idx, s in cands:
            t = count_tokens(s)
            if used + t > self.summary_budget:
                continue
            kept.append((idx, s))
            used += t
        kept.sort()
        return " ".join(s for _, s in kept)

    def context(self, query: str = "") -> str:
        summ = self.summary()
        recent = _fmt(self.msgs[-self.recent_messages :])
        return (f"Summary of earlier conversation: {summ}\n" if summ else "") + recent


class VectorRecallMemory(FullHistoryMemory):
    """Embed each user turn; at prompt time include the top-k turns most
    similar to the current query plus the last few messages."""

    name = "vector_recall"

    def __init__(self, embedder, k: int = 3, recent_messages: int = 4):
        super().__init__()
        self.embedder = embedder
        self.k = k
        self.recent_messages = recent_messages
        self._vecs: list[np.ndarray] = []
        self._idx: list[int] = []

    def add(self, role: str, text: str) -> None:
        super().add(role, text)
        if role == "user":
            self._vecs.append(self.embedder.encode([text])[0])
            self._idx.append(len(self.msgs) - 1)

    def context(self, query: str = "") -> str:
        n = len(self.msgs)
        recent_start = max(0, n - self.recent_messages)
        picked: list[int] = []
        if query and self._vecs:
            sims = np.stack(self._vecs) @ self.embedder.encode([query])[0]
            for j in np.argsort(-sims):
                i = self._idx[int(j)]
                if i < recent_start:
                    picked.append(i)
                if len(picked) == self.k:
                    break
        recalled = _fmt([self.msgs[i] for i in sorted(picked)])
        recent = _fmt(self.msgs[recent_start:])
        return (f"Relevant earlier messages:\n{recalled}\n" if recalled else "") + recent
