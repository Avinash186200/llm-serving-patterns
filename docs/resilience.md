# Resilience

## Idea

LLM APIs fail: rate limits, 5xx errors, slow responses, full outages. Five tools, used together:

| tool | job |
|---|---|
| token bucket | do not send more than the provider allows (5 requests/s, burst 10 here) |
| timeout | cap the time spent waiting on one call (2 s) |
| retry with exponential backoff + full jitter | wait `uniform(0, min(4 s, 0.2 s x 2^attempt))`, then try again; up to 4 attempts |
| circuit breaker | after 5 consecutive failures, stop calling for 5 s, then let one trial call through |
| fallback model | if the primary gives up or the breaker is open, call a second provider |

Jitter matters because many callers retrying on the same schedule hit the provider at the same moment. Full jitter spreads them out.

## Benchmark

`python -m servepat.cli bench resilience`

`FaultyProvider` runs on a simulated clock (`SimClock`), so 2000 requests and over 1600 simulated seconds run in under a second and reproduce exactly.

- Primary: 0.5-0.8 s normal latency, 10% fast errors, 5% spikes of 8 s, a full outage from 400 s to 520 s.
- Fallback: 0.9-1.2 s latency, 2% errors, 1% spikes, no outage.
- Requests are sent one after another with 0.2 s between them.

Because errors are fast (0.05 s), many requests land inside the outage window. That is why the outage has a large effect on the no-retry success rate.

## Results

| strategy | success rate | latency p50 | latency p95 | latency p99 | calls per request | served by fallback | breaker opened |
|---|---|---|---|---|---|---|---|
| no retry, no timeout | 0.695 | 0.59 s | 0.79 s | 8.00 s | 1.00 | 0.000 | 0 |
| no retry | 0.653 | 0.59 s | 0.79 s | 2.00 s | 1.00 | 0.000 | 0 |
| retry | 0.944 | 0.67 s | 1.40 s | 2.93 s | 1.32 | 0.000 | 0 |
| retry + breaker + fallback | 0.999 | 0.67 s | 1.30 s | 2.90 s | 1.17 | 0.048 | 21 |

What I read from this:

- **A timeout alone** costs a few points of success (calls that would have finished after 8 s are cut) but caps p99 at 2 s instead of 8 s. For an interactive product I would take that.
- **Retry** fixes random errors and spikes: 65% to 94%, for 32% more calls. It cannot fix the outage; retrying a dead provider just burns calls and time.
- **Breaker + fallback** covers the outage: 99.9% success. It also makes fewer calls than plain retry (1.17 vs 1.32 per request), because an open breaker stops calls to the dead provider. 4.8% of requests were answered by the fallback model.
- The remaining 0.1% are requests where the fallback also failed.

## What I would change for production

- Size token buckets from the provider's real limits, per key, and count tokens as well as requests.
- Honour `Retry-After` on 429 responses instead of my own backoff.
- Retry only errors worth retrying (429, 5xx, timeouts), never 400s.
- A retry budget (for example at most 10% extra calls per minute) so retries cannot multiply load during an outage.
- Share breaker state across instances and alert when it opens or when the fallback share rises.
- The fallback model is usually a different quality level, so log which model answered.
