# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-16

### Added

- `LLMProvider` protocol, `FakeProvider` and an optional OpenAI-compatible httpx provider.
- Semantic cache: exact-match and embedding-similarity caches, hashing and MiniLM embedders, threshold sweep benchmark.
- Model router: rules, TF-IDF + logistic regression classifier, large-model fallback, simulated model table, confidence sweep.
- Conversation memory: full history, sliding window, extractive summary buffer, vector recall; recall-by-distance benchmark.
- Resilience: token bucket, timeout, retry with exponential backoff and full jitter, circuit breaker, fallback model; fault-injecting provider on a simulated clock.
- CLI `python -m servepat.cli bench {all,cache,router,memory,resilience}` writing `results/*.json` and `results/RESULTS.md`.
- Unit tests, benchmark smoke test, reproducibility test, CI on ubuntu.
- Docs: methodology, one doc per pattern, walkthrough, interview notes.
