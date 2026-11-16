"""Three-tier model router: rules -> classifier -> fallback to the large model.

The router is real code and is measured for real. The models it routes to
are simulated with the cost/latency table in MODEL_TABLE.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

TIERS = ("small", "medium", "large")
TIER_RANK = {t: i for i, t in enumerate(TIERS)}

# Simulated model table. Prices are per 1M tokens, in USD, and sit in the
# range of public list prices for small / mid / frontier models in 2026.
# Latency: time to first token + tokens / throughput. These are assumptions,
# not measurements; change them here and rerun.
MODEL_TABLE = {
    "small": {"usd_per_1m_in": 0.15, "usd_per_1m_out": 0.60, "ttft_s": 0.20, "tok_per_s": 150},
    "medium": {"usd_per_1m_in": 1.00, "usd_per_1m_out": 4.00, "ttft_s": 0.40, "tok_per_s": 90},
    "large": {"usd_per_1m_in": 5.00, "usd_per_1m_out": 20.00, "ttft_s": 0.80, "tok_per_s": 50},
}
# Assumed output length by the task's true tier (harder tasks write more).
OUTPUT_TOKENS = {"small": 40, "medium": 200, "large": 600}

RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^(hi|hello|hey|thanks|thank you|good (morning|evening))\b", re.I), "small"),
    (re.compile(r"\b(translate|synonym|spell|opening hours|log out|status of)\b", re.I), "small"),
    (re.compile(r"\b(step by step|prove|design doc|architecture|trade-offs?|deadlock|race)\b", re.I), "large"),
    (re.compile(r"\b(summari[sz]e|extract|regex|sql query)\b", re.I), "medium"),
]


def rule_route(text: str) -> str | None:
    for pat, tier in RULES:
        if pat.search(text):
            return tier
    return None


@dataclass
class Decision:
    tier: str
    stage: str  # rule | classifier | fallback | fixed


class TierClassifier:
    """TF-IDF (word 1-2 grams) + logistic regression."""

    def __init__(self, seed: int = 0):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        self.pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
            LogisticRegression(max_iter=2000, C=4.0, random_state=seed),
        )

    def fit(self, texts: list[str], tiers: list[str]) -> "TierClassifier":
        self.pipe.fit(texts, tiers)
        return self

    def predict_proba(self, text: str) -> dict[str, float]:
        p = self.pipe.predict_proba([text])[0]
        return dict(zip(self.pipe.classes_, map(float, p)))


class Router:
    def __init__(self, classifier: TierClassifier | None = None, min_confidence: float = 0.6, use_rules: bool = True):
        self.classifier = classifier
        self.min_confidence = min_confidence
        self.use_rules = use_rules

    def route(self, text: str) -> Decision:
        if self.use_rules:
            r = rule_route(text)
            if r:
                return Decision(r, "rule")
        if self.classifier is not None:
            probs = self.classifier.predict_proba(text)
            best = max(probs, key=probs.get)
            if probs[best] >= self.min_confidence:
                return Decision(best, "classifier")
        return Decision("large", "fallback")


def simulated_call(tier: str, prompt_tokens: int, output_tokens: int) -> tuple[float, float]:
    """Return (cost_usd, latency_s) for one call under MODEL_TABLE."""
    m = MODEL_TABLE[tier]
    cost = prompt_tokens * m["usd_per_1m_in"] / 1e6 + output_tokens * m["usd_per_1m_out"] / 1e6
    lat = m["ttft_s"] + output_tokens / m["tok_per_s"]
    return cost, lat
