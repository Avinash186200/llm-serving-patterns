"""Seeded synthetic datasets for the four benchmarks.

Everything is generated from templates with a fixed seed, so the data is
the same on every machine and nothing needs to be downloaded.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

# ---------------------------------------------------------------- cache data
# A "canonical question" is (family, entity). Two queries are true
# duplicates only if both family and entity match. Same family + different
# entity is a hard negative: it looks almost the same but needs a different
# answer ("reset password on iOS" vs "reset password on Android").

CACHE_FAMILIES: dict[str, tuple[list[str], list[str]]] = {
    "reset_password": (
        [
            "How do I reset my password on {e}?",
            "I forgot my password, how can I reset it on {e}?",
            "Steps to change a forgotten password using {e}",
            "Reset password {e}",
            "What is the way to recover my account password on {e}?",
        ],
        ["iOS", "Android", "the web app", "Windows", "macOS", "Linux", "a smart TV", "the desktop app"],
    ),
    "refund_policy": (
        [
            "What is the refund policy for {e}?",
            "Can I get my money back on {e}?",
            "How do refunds work for {e}?",
            "Refund rules {e}",
            "If I return {e}, will I be refunded?",
        ],
        ["shoes", "laptops", "phones", "furniture", "books", "gift cards", "groceries", "headphones"],
    ),
    "shipping_time": (
        [
            "How long does shipping to {e} take?",
            "What is the delivery time to {e}?",
            "When will my order arrive in {e}?",
            "Shipping time {e}",
            "How many days for delivery to {e}?",
        ],
        ["Canada", "Germany", "India", "Brazil", "Japan", "Australia", "Mexico", "France"],
    ),
    "plan_price": (
        [
            "How much does the {e} plan cost?",
            "What is the price of the {e} plan?",
            "Monthly fee for the {e} plan",
            "{e} plan pricing",
            "What do I pay per month on the {e} plan?",
        ],
        ["basic", "standard", "premium", "family", "student", "business", "enterprise", "starter"],
    ),
    "cancel": (
        [
            "How do I cancel my {e}?",
            "I want to cancel my {e}, what should I do?",
            "Steps to cancel a {e}",
            "Cancel {e}",
            "Where can I stop my {e}?",
        ],
        ["subscription", "order", "booking", "free trial", "auto renewal", "membership", "pre-order", "delivery"],
    ),
    "api_limit": (
        [
            "What is the rate limit for the {e} endpoint?",
            "How many requests per minute can I send to the {e} endpoint?",
            "Request quota for the {e} endpoint",
            "{e} endpoint rate limit",
            "Is there a cap on calls to the {e} endpoint?",
        ],
        ["search", "upload", "login", "export", "billing", "users", "reports", "webhooks"],
    ),
    "opening_hours": (
        [
            "What are the opening hours of the {e} store?",
            "When does the {e} store open?",
            "Is the {e} store open on weekends?",
            "{e} store hours",
            "What time does the {e} branch close?",
        ],
        ["downtown", "airport", "north", "south", "east", "west", "mall", "harbour"],
    ),
    "convert": (
        [
            "How do I export my data to {e}?",
            "Can I download my data as {e}?",
            "Export data in {e} format",
            "{e} export",
            "Is there a way to save my records as {e}?",
        ],
        ["CSV", "PDF", "Excel", "JSON", "XML", "Parquet", "plain text", "a zip file"],
    ),
}


@dataclass(frozen=True)
class CacheQuery:
    text: str
    canon: str  # family|entity
    kind: str   # seed | exact_repeat | paraphrase | new


def cache_dataset(seed: int = 7) -> tuple[list[CacheQuery], list[CacheQuery]]:
    """Return (seeds, stream).

    seeds: one phrasing for half of the canonical questions; these warm the cache.
    stream: exact repeats of seeds, paraphrases of seeds (should hit) and
    questions whose canonical is not in the cache (should miss; many are
    hard negatives that differ only in the entity).
    """
    rng = random.Random(seed)
    seeds, stream = [], []
    for fam, (tmpls, ents) in CACHE_FAMILIES.items():
        ents = ents[:]
        rng.shuffle(ents)
        cached, uncached = ents[:4], ents[4:]
        for e in cached:
            order = list(range(len(tmpls)))
            rng.shuffle(order)
            canon = f"{fam}|{e}"
            s = tmpls[order[0]].format(e=e)
            seeds.append(CacheQuery(s, canon, "seed"))
            stream.append(CacheQuery(s, canon, "exact_repeat"))
            for j in order[1:]:
                stream.append(CacheQuery(tmpls[j].format(e=e), canon, "paraphrase"))
        for e in uncached:
            for j in rng.sample(range(len(tmpls)), 3):
                stream.append(CacheQuery(tmpls[j].format(e=e), f"{fam}|{e}", "new"))
    rng.shuffle(stream)
    return seeds, stream


# --------------------------------------------------------------- router data
# Tier = the smallest model tier that can do the task well.
#   small : greetings, FAQ lookups, short rewrites
#   medium: summaries, extraction, simple code
#   large : multi-step reasoning, long-form analysis, hard code

ROUTER_TEMPLATES: dict[str, list[str]] = {
    "small": [
        "hi there", "hello, are you there?", "thanks a lot", "good morning",
        "what are your opening hours", "where is my order {n}", "what is the status of ticket {n}",
        "translate '{w}' to French", "fix the spelling in: '{w} is gud'", "what does {w} mean",
        "give me a synonym for {w}", "is the {w} feature free", "how do I log out",
        "what time zone is the support team in", "spell {w} backwards",
    ],
    "medium": [
        "summarise this email about {w} in three bullets", "extract the dates and amounts from this invoice {n}",
        "write a python function that reverses a string", "turn these notes on {w} into a short paragraph",
        "classify this review of {w} as positive or negative", "write a SQL query that counts orders per day",
        "rewrite this paragraph about {w} in a formal tone", "list the key points of this {w} article",
        "convert this JSON with {n} records to a CSV header", "draft a polite reply declining the {w} meeting",
        "explain what a {w} is to a beginner", "write a regex that matches order ids like {n}",
    ],
    "large": [
        "compare three architectures for a {w} system and recommend one with trade-offs",
        "debug why this concurrent {w} service deadlocks under load and propose a fix",
        "plan a migration of {n} services from a monolith, step by step with risks",
        "prove that the {w} algorithm terminates and analyse its complexity",
        "write a design doc for a multi-region {w} store with failover",
        "analyse this quarterly report on {w} and explain the drivers of the change",
        "refactor this {n}-line legacy module into testable components and explain each step",
        "reason step by step about whether the {w} pricing change will raise revenue",
        "design an evaluation plan for a {w} recommendation model including metrics and pitfalls",
        "find the bug in this distributed {w} lock implementation and explain the race",
    ],
}
ROUTER_FILL_W = [
    "billing", "search", "payments", "caching", "inventory", "streaming", "auth", "graph", "queue",
    "ledger", "chat", "analytics", "scheduler", "pricing", "logging", "routing",
]
ROUTER_PREFIX = ["", "", "", "please ", "can you ", "quick one: ", "hey, ", "I need you to "]


@dataclass(frozen=True)
class RouteItem:
    text: str
    tier: str


def router_dataset(seed: int = 11, per_tier: int = 200) -> tuple[list[RouteItem], list[RouteItem]]:
    """Return (train, test). Templates are split between train and test so
    the classifier is tested on phrasings it never saw (harder, more honest)."""
    rng = random.Random(seed)
    train, test = [], []
    for tier, tmpls in ROUTER_TEMPLATES.items():
        t = tmpls[:]
        rng.shuffle(t)
        cut = int(len(t) * 0.7)
        for split, pool, n in ((train, t[:cut], per_tier), (test, t[cut:], per_tier // 2)):
            for _ in range(n):
                s = rng.choice(pool).format(w=rng.choice(ROUTER_FILL_W), n=rng.randint(100, 9999))
                split.append(RouteItem(rng.choice(ROUTER_PREFIX) + s, tier))
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


# --------------------------------------------------------------- memory data
FACTS = [
    ("My dog's name is {v}.", "What is my dog's name?", ["Rex", "Biscuit", "Luna", "Pepper", "Milo", "Nova"]),
    ("I live in {v}.", "Which city do I live in?", ["Lisbon", "Osaka", "Denver", "Nairobi", "Perth", "Oslo"]),
    ("My order number is {v}.", "What is my order number?", ["A-4471", "B-9032", "C-1185", "D-7720", "E-3309"]),
    ("I am allergic to {v}.", "What am I allergic to?", ["peanuts", "shellfish", "penicillin", "pollen", "latex"]),
    ("My favourite colour is {v}.", "What is my favourite colour?", ["teal", "maroon", "amber", "violet", "olive"]),
    ("My manager is called {v}.", "What is my manager called?", ["Priya", "Tomas", "Ingrid", "Kofi", "Mei"]),
    ("My budget for the trip is {v} dollars.", "What is my trip budget?", ["1200", "3400", "800", "5600", "2100"]),
    ("I drive a {v}.", "What car do I drive?", ["hatchback", "pickup truck", "minivan", "roadster", "sedan"]),
]
FILLER_USER = [
    "Can you tell me a fun fact about {t}?",
    "What is a good way to learn {t}?",
    "I watched a show about {t} yesterday.",
    "I think {t} is overrated.",
    "Give me one tip about {t}.",
    "My friend keeps talking about {t}.",
    "I read an article on {t} this morning.",
    "Is {t} hard to get into?",
]
FILLER_TOPICS = [
    "astronomy", "baking", "chess", "gardening", "jazz", "kayaking", "origami", "photography",
    "pottery", "running", "sailing", "sushi", "tennis", "volcanoes", "woodwork", "yoga",
]


@dataclass
class Dialogue:
    turns: list[str]       # user turns; assistant replies are generated by the bench
    question: str          # asked after the last turn
    answer: str
    distance: int          # turns between the fact and the question


def memory_dataset(distances=(1, 3, 6, 12, 24, 48), per_distance: int = 40, seed: int = 5) -> list[Dialogue]:
    rng = random.Random(seed)
    out = []
    for d in distances:
        for _ in range(per_distance):
            stmt, q, vals = rng.choice(FACTS)
            v = rng.choice(vals)
            turns = [stmt.format(v=v)]
            for _ in range(d - 1):
                turns.append(rng.choice(FILLER_USER).format(t=rng.choice(FILLER_TOPICS)))
            out.append(Dialogue(turns, q, v, d))
    return out
