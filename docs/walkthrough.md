# Walkthrough

How to run everything and read the output, in order.

## 1. Install and test

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

24 tests: unit tests per pattern, a smoke test that runs all four benchmarks into a temp folder, and a test that checks the committed `results/*.json` still match a fresh run.

## 2. Run the benchmarks

```bash
python -m servepat.cli bench all
```

This writes `results/cache_hashing.json`, `router.json`, `memory_hashing.json`, `resilience.json` and rebuilds `results/RESULTS.md`, then prints it.

For the MiniLM rows:

```bash
pip install -e ".[embed]"
python -m servepat.cli bench cache --embedder minilm
python -m servepat.cli bench memory --embedder minilm
```

## 3. Use a pattern in code

```python
from servepat.cache import SemanticCache
from servepat.embed import get_embedder
from servepat.providers import FakeProvider

llm = FakeProvider()
cache = SemanticCache(get_embedder("hashing"), threshold=0.90)

def answer(q: str) -> str:
    hit = cache.get(q)
    if hit.hit:
        return hit.value
    out = llm.complete(q).text
    cache.put(q, out)
    return out
```

```python
from servepat.router import Router, TierClassifier
clf = TierClassifier().fit(train_texts, train_tiers)
router = Router(clf, min_confidence=0.6)
router.route("summarise this email in three bullets")   # Decision(tier='medium', stage='rule')
```

```python
from servepat.resilience import Policy, RealClock, ResilientCaller
caller = ResilientCaller(primary, RealClock(), Policy(max_attempts=4, use_breaker=True, use_fallback=True),
                         fallback=secondary)
result = caller.complete("hello")   # CallResult(ok, latency_s, attempts, served_by, errors)
```

Any object with a `name` and a `complete(prompt, timeout_s=...)` method works as a provider (`providers.LLMProvider`).

## 4. Read the results

- Cache: look at false-hit rate next to cost saved. Pick the lowest threshold whose false-hit rate you can live with.
- Router: look at task success next to cost. Accuracy alone hides under-routing.
- Memory: look at recall at long distances next to prompt tokens.
- Resilience: look at success rate next to calls per request and p99.

## 5. Change an assumption

Model prices and latencies are in `router.MODEL_TABLE`. Fault rates are in `bench.RES_SETUP`. Memory settings are in `bench.bench_memory`. Change one, rerun `bench all`, and the tables update. Then rerun the tests: the reproducibility test will fail until the new JSON is committed, which is the point.
