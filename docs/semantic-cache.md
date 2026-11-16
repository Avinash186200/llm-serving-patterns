# Semantic cache

## Idea

An exact-match cache only helps when the same text comes back. Users rephrase. A semantic cache embeds each question and serves a stored answer if the nearest stored question is similar enough (cosine similarity >= threshold).

The risk: two questions can be very similar and still need different answers. "How do I reset my password on iOS?" and "How do I reset my password on Android?" are close in embedding space. Serving one answer for the other is a false hit: a wrong answer, delivered fast and with confidence.

## Code

- `cache.ExactCache`: normalises text (lowercase, spaces, trailing punctuation) and looks it up in a dict.
- `cache.SemanticCache`: keeps a matrix of unit vectors; a lookup is one matrix-vector product and an argmax.
- `embed.HashingEmbedder`: word, bigram and character-trigram features hashed into 2048 dimensions. No model; used in CI.
- `embed.MiniLMEmbedder`: sentence-transformers `all-MiniLM-L6-v2` on CPU.

## Benchmark

`python -m servepat.cli bench cache --embedder {hashing,minilm}`

- 32 cached questions (4 entities per family are cached, 4 are not).
- 256 queries: 32 exact repeats, 128 paraphrases of cached questions, 96 questions whose answer is not cached (3 phrasings for each uncached entity).
- A hit is correct if the cached question has the same family and entity.
- Cost model: each miss is a call to the simulated large model, $5 per 1M input and $20 per 1M output tokens, 200 output tokens, a 100-token system prompt. Hits are free. Embedding cost is ignored.

## Results (MiniLM)

| threshold | hit rate | false-hit rate | precision | recall of reusable | cost saved |
|---|---|---|---|---|---|
| 0.70 | 0.742 | 0.219 | 0.705 | 0.838 | 74.3% |
| 0.75 | 0.609 | 0.152 | 0.750 | 0.731 | 61.0% |
| 0.80 | 0.449 | 0.066 | 0.852 | 0.613 | 44.9% |
| 0.85 | 0.324 | 0.016 | 0.952 | 0.494 | 32.4% |
| 0.90 | 0.207 | 0.000 | 1.000 | 0.331 | 20.7% |
| 0.95 | 0.152 | 0.000 | 1.000 | 0.244 | 15.2% |

Exact match: hit rate 0.125, no false hits, 12.5% saved.

What I read from this:

- **Cost saved and wrong answers rise together.** Below 0.80 much of the "saving" is wrong answers: at 0.70, 21.9% of all queries get someone else's answer.
- **0.90 is the safe point on this data**: no false hits and 20.7% saved, against 12.5% for exact match. The semantic part adds about 8 points of savings safely.
- **0.85 is the aggressive point**: 32.4% saved, 1.6% of queries wrong. Whether that is acceptable depends on the domain. For general FAQs maybe; for account data, no.
- **Recall stays low.** Even at 0.85, only half of the reusable queries hit. Short keyword queries ("Reset password iOS") sit far from full sentences in embedding space.
- **The embedder matters.** At 0.85 the hashing embedder saves 16.0% (precision 0.927) against 32.4% for MiniLM. Hashing is fine for near-exact repeats and not much more.
- **Latency:** MiniLM lookup is 5.9 ms p50 on my laptop CPU, almost all of it embedding the query. Against a model call measured in seconds this is small, but it is paid on every miss too.

## What I would change for production

- Check entities before serving a hit: if the numbers, product names or platforms in the two questions differ, treat it as a miss. That targets exactly the false hits seen here.
- Scope keys by model version, prompt version and tenant; TTL and invalidation when the source data changes.
- Redis or a vector database with an ANN index once the store has more than tens of thousands of entries.
- Log near-misses (similarity just under the threshold), label a sample each week, and move the threshold from data.
