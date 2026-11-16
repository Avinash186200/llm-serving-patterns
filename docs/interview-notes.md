# Interview notes

Short answers in plain words, based on the numbers in `results/`. The data is synthetic and the model calls are simulated, and I say so when asked.

## Caching

**How does a semantic cache work?**
I embed the question, find the nearest cached question, and if the cosine similarity is above a threshold I return its stored answer. No model call.

**What can go wrong?**
False hits. Two questions can look the same and need different answers, like "reset password on iOS" vs "on Android". In my test, with MiniLM at threshold 0.80, 6.6% of all queries got a wrong cached answer. At 0.70 it was 21.9%.

**How did you choose the threshold?**
I swept it from 0.30 to 0.95 on a labelled set with paraphrases and near-duplicates. At 0.90 there were no false hits and it saved 20.7% of cost. At 0.85 it saved 32.4% with 1.6% wrong answers. Exact match alone saved 12.5%. I would start at 0.90 and only lower it after labelling near-misses from real traffic.

**How much does it cost in latency?**
About 6 ms per lookup on a laptop CPU with MiniLM, almost all of it embedding the query. Small next to a model call, but it is paid on misses too.

**What would you do in production?**
Redis or a vector database, keys scoped by model and prompt version, a TTL, and an entity check before serving a hit so different numbers or product names force a miss.

## Model routing

**How does your router work?**
Three stages. Regex rules for obvious cases, then a TF-IDF + logistic regression classifier that only routes when it is confident, then everything else goes to the large model.

**Did it save money?**
On my test set, rules + classifier cost 28% less than always using the large model ($4.45 vs $6.15 per 1,000 queries, simulated prices) and cut p50 latency from 4.8 s to 2.6 s.

**What did it cost in quality?**
15% of queries went to a model that was too small. Always-large gets 100% by definition. Rules only got 91.7% but saved just 21%. That is the trade-off, and I would not ship a router without an eval gate.

**Why not just maximise routing accuracy?**
Because errors are not equal. Sending an easy query to a big model wastes money. Sending a hard query to a small model breaks the answer. I track task success, meaning the query reached a model capable of it.

**What would you add?**
Escalation: if the small model's answer fails a cheap check, retry on the large model. And an eval set from real traffic as a release gate.

## Conversation memory

**What are the options?**
Full history, a sliding window, a summary buffer, and vector recall that retrieves the most relevant old turns.

**How did you compare them?**
I stated a fact early and asked about it 1 to 48 turns later, 240 dialogues, and checked if the fact made it into the prompt.

**Results?**
Full history always had it but sent 1103 tokens at 48 turns. The sliding window was perfect until the fact left the window, then zero. The summary buffer dropped to 53% at 48 turns. Vector recall had 100% at 83 tokens, about 13x fewer than full history.

**Is vector recall really that good?**
Not in general. My test is easy for it: the question shares words with the fact and there is one fact of each kind. It fails when the user rephrases a lot or a fact gets updated. In production I would add an explicit user-facts store that overwrites old values.

**Why is your summariser not an LLM?**
So the benchmark runs offline and gives the same result every time. It is extractive. An LLM summary would be better, but it still has a budget, so the same trade-off applies.

## Resilience

**How do you handle a flaky LLM API?**
A token bucket so I stay under the rate limit, a timeout on each call, retries with exponential backoff and full jitter, a circuit breaker, and a fallback model.

**What did each piece buy you?**
Against a fake provider with 10% errors, 5% slow spikes and a two-minute outage: no retry got 65% success, retry got 94%, and retry + breaker + fallback got 99.9%.

**Doesn't retrying make outages worse?**
It can. Plain retry made 1.32 calls per request. With the breaker it was 1.17, even though success went up, because the breaker stops calling a provider that is down. In production I would also add a retry budget and honour `Retry-After`.

**Why a timeout if it lowers success?**
In my run the 2 s timeout cost about 4 points of success but cut p99 from 8 s to 2 s. For users waiting on a screen, a fast failure plus a retry is better than an 8 s hang.

**Why jitter?**
If many callers back off on the same schedule they all retry at the same moment and hit the provider together. Random waits spread them out.

## Making measured claims

**How do you know your numbers are right?**
Every number comes from a JSON file written by a seeded benchmark. One command rebuilds all of them, and a test reruns the benchmarks and fails if the committed numbers change. I say clearly which parts are real (cache lookups, router decisions, memory contents) and which are simulated (model cost, latency and faults).
