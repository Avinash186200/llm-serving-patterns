# Model router

## Idea

Most requests do not need the largest model. A router sends each request to the cheapest model that can do it. Three stages, cheapest first:

1. **Rules:** regexes for obvious cases (greetings, "translate", "summarise", "step by step", "prove"). Microseconds, fully predictable.
2. **Classifier:** TF-IDF (word 1-2 grams) + logistic regression, trained on labelled queries. It routes only when its top probability is at least `min_confidence`.
3. **Fallback:** anything left goes to the large model. When unsure, pay more rather than fail.

## What is real and what is simulated

The router code, its training and its decisions are real and measured. The models it routes to are simulated from `router.MODEL_TABLE`:

| tier | $/1M in | $/1M out | TTFT s | tokens/s |
|---|---|---|---|---|
| small | 0.15 | 0.6 | 0.2 | 150 |
| medium | 1.0 | 4.0 | 0.4 | 90 |
| large | 5.0 | 20.0 | 0.8 | 50 |

Output length depends on the task's true tier (40, 200 or 600 tokens). A 100-token system prompt is added to every call. Task success is a proxy: a query succeeds if it went to a model at or above the tier it needs.

## Data

600 training and 300 test queries, balanced across tiers. The 37 templates are split 70/30 before generation, so test phrasings are new to the classifier. Random prefixes ("please", "quick one:") add noise.

## Results

| strategy | routing accuracy | task success | cost per 1k queries | latency p50 | latency p95 | router overhead p50 |
|---|---|---|---|---|---|---|
| always large | 0.333 | 1.000 | $6.154 | 4.80 s | 12.80 s | 0.001 ms |
| always small | 0.333 | 0.333 | $0.185 | 1.53 s | 4.20 s | 0.001 ms |
| rules only | 0.563 | 0.917 | $4.853 | 4.20 s | 12.80 s | 0.004 ms |
| classifier only | 0.640 | 0.813 | $4.231 | 2.62 s | 12.80 s | 0.321 ms |
| rules + classifier (0.6) | 0.647 | 0.850 | $4.451 | 2.62 s | 12.80 s | 0.006 ms |

Confidence sweep for rules + classifier:

| min confidence | routing accuracy | task success | cost per 1k |
|---|---|---|---|
| 0.4 | 0.680 | 0.847 | $4.367 |
| 0.5 | 0.660 | 0.850 | $4.433 |
| 0.6 | 0.647 | 0.850 | $4.451 |
| 0.7 | 0.623 | 0.850 | $4.481 |
| 0.8 | 0.597 | 0.850 | $4.516 |
| 0.9 | 0.563 | 0.917 | $4.853 |

Router overhead is measured wall clock on my laptop. The rules + classifier p50 is low because half the queries stop at the rules stage.

What I read from this:

- **Rules only** is safe (91.7% success) because unmatched queries fall back to large, but it saves only 21%.
- **Rules + classifier** saves 28% and almost halves p50 latency, but 15% of queries go to a model that is too small. On this test set the classifier's mistakes are on phrasings it never saw.
- **Raising the confidence bar** sends more to the fallback. At 0.9 it behaves like rules only. The bar is the dial between cost and safety.
- **p95 latency does not move** because the slowest requests are long large-tier tasks, which end up on the large model in every strategy that handles them correctly.
- **Accuracy is not the metric to optimise.** Under-routing (too small a model) breaks the task; over-routing only costs money. That is why I report task success.

## What I would change for production

- An eval set from real traffic, labelled by tier, and a release gate: a new router ships only if task success stays above a fixed bar.
- Escalation: if the small model's output fails a cheap check (schema, refusal, low log-prob), retry on the large model. That turns many of the 15% failures into a slower success.
- Different confidence bars per predicted tier, since sending a large task to small is worse than the reverse.
- Log every decision with the request so the classifier can be retrained on real traffic.
