# Conversation memory

## Idea

An LLM has no memory. Every call gets only the history we choose to send. The choice is a trade-off between remembering and prompt size, which is cost and latency on every turn.

| strategy | what goes into the prompt |
|---|---|
| full history | every message |
| sliding window | the last 12 messages (6 turns) |
| summary buffer | the last 6 messages + a summary of older user turns, at most 60 tokens |
| vector recall | the 3 earlier user turns most similar to the current question + the last 4 messages |

The summariser is extractive and deterministic. It scores older user sentences (first person, contains a name or number) and keeps the best ones, newest first on ties, within the budget. No model call, so it runs offline. A real system would ask a small model for the summary. That would be better, but it would still have a budget and would still lose things.

## Benchmark

`python -m servepat.cli bench memory --embedder {hashing,minilm}`

240 dialogues. Turn 1 states a fact ("My order number is B-9032."). Filler turns follow ("I read an article on chess this morning."). Then the user asks ("What is my order number?") at distance 1, 3, 6, 12, 24 or 48 turns. Every assistant turn is the same short reply.

Recall = the fact's value appears in the prompt context sent with the question. This tests whether the fact reaches the model, which is an upper bound on whether the model answers correctly.

## Results

| strategy | recall @1 | @3 | @6 | @12 | @24 | @48 | prompt tokens @48 | mean prompt tokens per turn @48 |
|---|---|---|---|---|---|---|---|---|
| full history | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1103 | 544 |
| sliding window | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 144 | 135 |
| summary buffer | 1.00 | 1.00 | 1.00 | 1.00 | 0.62 | 0.53 | 138 | 123 |
| vector recall (hashing) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 83 | 83 |
| vector recall (MiniLM) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 85 | 83 |

What I read from this:

- **Full history** is always right and grows linearly. At 48 turns it sends 1103 tokens for a one-line question, and a long session will eventually hit the context limit.
- **Sliding window** is a cliff: perfect until the fact leaves the window, then zero. Cheap and predictable, but it forgets everything older.
- **Summary buffer** degrades gradually. Facts without a name or number ("allergic to peanuts") score the same as filler like "I watched a show about jazz", so as the conversation grows they lose the competition for the 60-token budget.
- **Vector recall** found every fact with 13x fewer tokens than full history. Read the limit below before trusting that.

## Limit of this test

The question shares words with the fact ("order number" in both), and there is only one fact of each kind. Vector recall fails in practice when:

- the question uses different words from the fact ("where am I based?" vs "I live in Lisbon"),
- a fact was updated ("actually I moved to Oslo") and both versions are retrieved,
- the answer needs several turns combined.

A harder test with paraphrased questions and updated facts is the next thing I would add.

## What I would change for production

Vector recall over stored turns, plus a short recent window, plus an explicit user-facts store (key-value, overwritten when a fact changes) that is always included. Turns stored in Postgres with pgvector, keyed by conversation and user. A small model writes summaries for very long sessions.
