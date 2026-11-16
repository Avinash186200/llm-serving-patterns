from servepat.cache import ExactCache, SemanticCache, normalise
from servepat.datasets import cache_dataset
from servepat.embed import HashingEmbedder


def test_normalise():
    assert normalise("  How do I Reset?  ") == "how do i reset"


def test_exact_cache_hit_and_miss():
    c = ExactCache()
    c.put("Reset password iOS?", "a")
    assert c.get("reset password ios").hit
    assert not c.get("reset password android").hit


def test_semantic_threshold_controls_hits():
    emb = HashingEmbedder()
    c = SemanticCache(emb, threshold=0.99)
    c.put("How do I reset my password on iOS?", "ios")
    assert c.get("How do I reset my password on iOS?").hit  # identical text, cosine 1
    assert not c.get("What are the opening hours of the airport store?").hit
    c.threshold = 0.0
    assert c.get("anything at all").hit  # threshold 0 serves everything: the false-hit risk


def test_empty_cache_misses():
    assert not SemanticCache(HashingEmbedder()).get("x").hit


def test_dataset_is_seeded_and_labelled():
    a, b = cache_dataset(7), cache_dataset(7)
    assert a == b
    seeds, stream = a
    assert {q.kind for q in stream} == {"exact_repeat", "paraphrase", "new"}
    cached = {q.canon for q in seeds}
    assert all((q.canon in cached) == (q.kind != "new") for q in stream)
