# Methodology

The rules I followed so that the numbers mean something.

## 1. Every number comes from a file

Each benchmark writes `results/<name>.json`. `results/RESULTS.md` is rendered from those files by code, and the README tables are copied from it. If a number is not in a JSON file, it is not in the docs.

## 2. Fixed seeds, one command

All data is generated from templates with fixed seeds (`datasets.py`). `python -m servepat.cli bench all` (or `make bench`) rebuilds everything in a few seconds on a laptop. A test (`test_committed_results_match_a_fresh_run`) reruns the benchmarks and checks that the committed JSON still matches, so the results cannot drift away from the code.

The only values that change between runs are wall-clock latencies in milliseconds (cache lookup, router overhead). They are marked as measured.

## 3. Real vs simulated, stated plainly

| part | real or simulated |
|---|---|
| cache lookups, hit/miss decisions, false hits | real |
| embeddings (hashing, MiniLM) | real |
| router decisions (rules, classifier, fallback) | real |
| memory contents sent to the model | real |
| model cost and latency | simulated from `router.MODEL_TABLE` |
| provider errors, spikes, outage | simulated by `FaultyProvider` on a `SimClock` |

The prices in `MODEL_TABLE` are assumptions in the range of public list prices for small, mid-size and frontier models. They make relative cost comparisons concrete. Change them and rerun; nothing else depends on them.

## 4. Labelled data with hard cases

- **Cache:** 8 question families x 8 entities. A true duplicate needs the same family and the same entity. Same family with a different entity is a hard negative, which is the realistic failure case.
- **Router:** 37 templates in 3 tiers. Templates are split 70/30 before generating queries, so the test set has phrasings the classifier never saw. This lowers accuracy, and it is the honest number.
- **Memory:** 8 fact types, stated once, then asked about after 1, 3, 6, 12, 24 or 48 turns, 40 dialogues per distance. Filler turns include first-person sentences that compete with facts in the summary.
- **Resilience:** 2000 sequential requests, 10% random errors, 5% spikes of 8 s, one 120 s outage.

## 5. Report the trade-off, not the best point

Each benchmark reports the cost side and the quality side together: hit rate with false-hit rate, cost with task success, tokens with recall, success with calls made. The docs say which point I would pick and why.

## 6. Offline by default

CI uses the hashing embedder and fake providers, with `HF_HUB_OFFLINE=1`. MiniLM numbers come from a local run with `--embedder minilm`; their JSON files are committed but CI does not regenerate them.

## 7. Token counting

`tokens.count_tokens` splits on words and punctuation. A BPE tokenizer gives roughly 1.3 tokens per English word, so these counts are a lower bound. All comparisons use the same counter.
