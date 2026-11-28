# llm-serving-patterns

[![tests](https://github.com/Avinash186200/llm-serving-patterns/actions/workflows/ci.yml/badge.svg)](https://github.com/Avinash186200/llm-serving-patterns/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

I built four patterns that sit between an application and an LLM: a semantic cache, a model router, conversation memory, and a resilience layer. Each one has a benchmark that produces real numbers, saved as JSON in `results/`. Every number in this README comes from those files, and one command rebuilds them.

## Watch

- Video walkthrough: [AI Agent Interview Questions (2026): Memory, Caching, Routing + 7 More, With Answers](https://youtu.be/_rVcMiSIjro)
- Video walkthrough: [LLM Retries, Failover and Circuit Breakers Explained](https://youtu.be/6-v_9HkONxM)
- Video walkthrough: [LLM Cost, Scaling to 1,000 Users and Safe Deploys](https://youtu.be/zrMGTiSirqA)

## What this is

A small Python package, `servepat`, with:

| pattern | what it does | what I compare |
|---|---|---|
| Semantic cache | serve a stored answer when a new question means the same thing as an old one | no cache, exact match, embedding similarity at 14 thresholds |
| Model router | send each request to the cheapest model that can do it | always-large, always-small, rules only, classifier only, rules + classifier |
| Conversation memory | decide what history goes into the next prompt | full history, sliding window, summary buffer, vector recall |
| Resilience | survive errors, slow calls and outages | no retry, retry, retry + circuit breaker + fallback model |

All model calls go through a vendor-neutral `LLMProvider` protocol. Tests and benchmarks use fake providers, so nothing needs a network or an API key. An optional OpenAI-compatible provider over httpx is included for trying the patterns against a real endpoint.

## Why I built it

"Add a semantic cache" or "route easy queries to a small model" are easy to say. The hard part is the number behind it: how many hits, how many wrong answers served, how much money, at what cost in quality. I wanted measured answers I can defend, with the trade-off visible, not a single good-looking figure.

## Results

Full tables, including every threshold, are in [results/RESULTS.md](results/RESULTS.md).

### 1. Semantic cache

32 questions are cached. 256 queries come in: 32 exact repeats, 128 paraphrases and 96 new questions. Most of the new ones are near-duplicates with a different entity ("reset password on iOS" vs "on Android"), which is where a semantic cache goes wrong. 160 of the 256 could be answered correctly from the cache.

| strategy | threshold | hit rate | false-hit rate | precision | cost saved | lookup p50 |
|---|---|---|---|---|---|---|
| exact match | - | 0.125 | 0.000 | 1.000 | 12.5% | 0.002 ms |
| MiniLM | 0.80 | 0.449 | 0.066 | 0.852 | 44.9% | 5.9 ms |
| MiniLM | 0.85 | 0.324 | 0.016 | 0.952 | 32.4% | 5.9 ms |
| MiniLM | 0.90 | 0.207 | 0.000 | 1.000 | 20.7% | 5.9 ms |
| hashing (offline) | 0.85 | 0.160 | 0.012 | 0.927 | 16.0% | 0.036 ms |
| hashing (offline) | 0.90 | 0.137 | 0.000 | 1.000 | 13.7% | 0.036 ms |

False-hit rate is the share of all queries that got a wrong cached answer. With MiniLM, going from 0.90 to 0.85 adds 11.7 points of hit rate and 1.6 points of wrong answers. At 0.80 the wrong answers reach 6.6%, which I would not ship for anything factual. Cost saved assumes each miss is one call to the simulated large model (see [docs/semantic-cache.md](docs/semantic-cache.md)).

### 2. Model router

600 training and 300 test queries in three tiers. Test queries use templates the classifier never saw. The router is real; the models are simulated from a documented cost and latency table.

| strategy | routing accuracy | task success | cost per 1k queries | latency p50 | latency p95 |
|---|---|---|---|---|---|
| always large | 0.333 | 1.000 | $6.154 | 4.80 s | 12.80 s |
| always small | 0.333 | 0.333 | $0.185 | 1.53 s | 4.20 s |
| rules only | 0.563 | 0.917 | $4.853 | 4.20 s | 12.80 s |
| classifier only | 0.640 | 0.813 | $4.231 | 2.62 s | 12.80 s |
| rules + classifier (conf 0.6) | 0.647 | 0.850 | $4.451 | 2.62 s | 12.80 s |

Task success means the query went to a model at or above the tier it needs. Rules + classifier costs 28% less than always-large and cuts p50 latency from 4.80 s to 2.62 s, but 15% of queries land on a model that is too small. That is the real price of routing on this data, and the reason I would gate a router on an eval set (see [docs/model-router.md](docs/model-router.md)).

### 3. Conversation memory

240 dialogues. A fact is stated, then 1 to 48 turns later the user asks about it. Recall means the fact is present in the prompt sent with the question.

| strategy | recall @1 | @3 | @6 | @12 | @24 | @48 | prompt tokens @48 |
|---|---|---|---|---|---|---|---|
| full history | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1103 |
| sliding window (12 messages) | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 144 |
| summary buffer (60-token summary) | 1.00 | 1.00 | 1.00 | 1.00 | 0.62 | 0.53 | 138 |
| vector recall (top-3, hashing) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 83 |
| vector recall (top-3, MiniLM) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 85 |

Full history works and grows without limit. The window drops facts the moment they fall out. The summary buffer degrades as low-value sentences compete for its budget. Vector recall is perfect here at 13x fewer tokens than full history, but this test is easy for it; see the limits below.

### 4. Resilience

2000 requests against a fake provider with 10% errors, 5% latency spikes of 8 s and a full outage from 400 s to 520 s, on a simulated clock.

| strategy | success rate | latency p50 | latency p95 | latency p99 | calls per request | served by fallback |
|---|---|---|---|---|---|---|
| no retry, no timeout | 0.695 | 0.59 s | 0.79 s | 8.00 s | 1.00 | 0.000 |
| no retry (2 s timeout) | 0.653 | 0.59 s | 0.79 s | 2.00 s | 1.00 | 0.000 |
| retry (4 attempts, full jitter) | 0.944 | 0.67 s | 1.40 s | 2.93 s | 1.32 | 0.000 |
| retry + breaker + fallback | 0.999 | 0.67 s | 1.30 s | 2.90 s | 1.17 | 0.048 |

Retries take success from 65% to 94%. The breaker and fallback model cover the outage and take it to 99.9% while making fewer calls than plain retry (1.17 vs 1.32 per request), because the breaker stops calls to a provider that is down. The timeout trades a few successes (spikes that would have finished) for a hard 2 s cap on p99.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
python -m servepat.cli bench all          # or: make bench  (offline, hashing embedder)
```

For the MiniLM rows:

```bash
pip install -e ".[embed]"
python -m servepat.cli bench cache --embedder minilm
python -m servepat.cli bench memory --embedder minilm
```

If the model download fails behind a proxy, download the model folder and set `SERVEPAT_MINILM_PATH` to it.

To try the patterns against a real endpoint, `pip install -e ".[http]"` and set `SERVEPAT_BASE_URL`, `SERVEPAT_MODEL` and, if needed, `SERVEPAT_API_KEY`. Nothing in the tests or benchmarks uses it.

## Repo layout

```
src/servepat/
  providers.py    LLMProvider protocol, FakeProvider, OpenAI-compatible httpx provider
  embed.py        hashing embedder (offline) and MiniLM embedder (optional)
  cache.py        ExactCache, SemanticCache
  router.py       rules, TF-IDF + logistic regression classifier, Router, simulated model table
  memory.py       full history, sliding window, summary buffer, vector recall
  resilience.py   TokenBucket, CircuitBreaker, retry with backoff + jitter, FaultyProvider, SimClock
  datasets.py     seeded synthetic data for all four benchmarks
  bench.py        the four benchmarks and the RESULTS.md renderer
  cli.py          python -m servepat.cli bench {all,cache,router,memory,resilience}
tests/            unit tests per pattern + benchmark smoke and reproducibility tests
results/          JSON per benchmark + RESULTS.md
docs/             methodology, one doc per pattern, walkthrough, interview notes
```

## What I would do in production

- **Cache:** Redis (or a vector database) instead of an in-process matrix, with a TTL per entry and invalidation when the source data changes. Scope the cache key by tenant, model version and prompt version. Start at a strict threshold (0.90 here), log near-misses, and lower it only after labelling them. Add an entity check (numbers, names, products must match) before serving a semantic hit; that is exactly the false-hit pattern this benchmark shows.
- **Router:** gate every router change on a labelled eval set, with a minimum task-success bar, not just accuracy. Add escalation: if the small model's answer fails a cheap check (schema, confidence, refusal), retry on the large model. Log the routing decision with each request so the router can be retrained on real traffic.
- **Memory:** vector recall plus a short recent window, with an explicit "user facts" store that updates when a fact changes. Store turns in Postgres with pgvector or a vector database, keyed by conversation. Use a small model to write summaries.
- **Resilience:** per-provider token buckets sized from the provider's actual limits, honour `Retry-After`, a retry budget so retries cannot multiply load during an outage, breaker state shared across instances, and alerts when the fallback share goes up.
- **All four:** metrics per pattern (hit rate, false-hit reports, route mix, fallback share), so the trade-offs above are watched on real traffic, not only in a benchmark.

## Limits

- **Synthetic data.** All datasets are template-generated. They are labelled and seeded, which makes the numbers reproducible, but real traffic is messier. The absolute numbers are about this data; the shape of each trade-off is what transfers.
- **Simulated model calls.** Router cost and latency, cache cost saved and the resilience provider are simulated from parameters in the code. The router decisions, cache lookups and memory contents are real.
- **Memory recall is a proxy.** It checks that the fact reaches the prompt, not that a model answers correctly. It is an upper bound on answer accuracy.
- **The memory test is easy for vector recall.** Questions share words with the fact, and there are no competing or updated facts ("actually I moved to Oslo"). Those are the cases where vector recall fails in practice, and this benchmark does not test them yet.
- **Token counts** use a word/punctuation split, not a real tokenizer. They are a lower bound; ratios between strategies hold.
- **Latency in ms** (cache lookup, router overhead) is measured on my laptop CPU and changes between machines. Everything else reproduces exactly.

## License

MIT. See [LICENSE](LICENSE).
