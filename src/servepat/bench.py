"""Benchmarks for the four patterns. Each writes results/<name>.json.
results/RESULTS.md is rebuilt from whatever JSON files exist.

Everything is seeded. The only numbers that change between machines are
the wall-clock latencies of cache lookups and router decisions (marked
"measured" in the output); everything else is deterministic.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from . import __version__
from .cache import ExactCache, SemanticCache
from .datasets import cache_dataset, memory_dataset, router_dataset
from .embed import get_embedder
from .memory import FullHistoryMemory, SlidingWindowMemory, SummaryBufferMemory, VectorRecallMemory
from .resilience import CircuitBreaker, FaultyProvider, Policy, ResilientCaller, SimClock, TokenBucket
from .router import MODEL_TABLE, OUTPUT_TOKENS, TIER_RANK, Router, TierClassifier, simulated_call
from .tokens import count_tokens

ASSISTANT_REPLY = "Got it. Here is a short answer about that."
SYSTEM_PROMPT_TOKENS = 100  # assumed fixed system prompt size, added to every call


def _pct(xs, q) -> float:
    return float(np.percentile(np.asarray(xs, dtype=float), q)) if len(xs) else 0.0


def _meta(**kw) -> dict:
    return {"version": __version__, "python": platform.python_version(), **kw}


def _save(out_dir: Path, name: str, data: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{name}.json"
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return p


# ------------------------------------------------------------------ cache
def bench_cache(embedder_kind: str = "hashing", out_dir: Path = Path("results"), seed: int = 7) -> dict:
    emb = get_embedder(embedder_kind)
    seeds, stream = cache_dataset(seed)
    cached = {q.canon for q in seeds}
    n = len(stream)
    reusable = sum(q.canon in cached for q in stream)

    # Cost assumption: every miss is one call to the "large" model.
    out_tokens = 200
    def call_cost(q):  # noqa: E306
        return simulated_call("large", count_tokens(q.text) + SYSTEM_PROMPT_TOKENS, out_tokens)

    # Exact cache
    ex = ExactCache()
    for s in seeds:
        ex.put(s.text, s.canon)
    ex_lat, ex_hits, ex_false = [], 0, 0
    for q in stream:
        t0 = time.perf_counter()
        r = ex.get(q.text)
        ex_lat.append((time.perf_counter() - t0) * 1e3)
        if r.hit:
            ex_hits += 1
            ex_false += r.value != q.canon

    # Semantic cache: embed once, then sweep the threshold over the same vectors.
    t0 = time.perf_counter()
    seed_vecs = emb.encode([s.text for s in seeds])
    q_vecs = emb.encode([q.text for q in stream])
    batch_embed_ms = (time.perf_counter() - t0) * 1e3 / (len(seeds) + n)

    sc = SemanticCache(emb)
    for s, v in zip(seeds, seed_vecs):
        sc.put(s.text, s.canon, vec=v)

    # Per-query latency (measured): embed one query + nearest-neighbour search.
    sem_lat = []
    for q in stream:
        t0 = time.perf_counter()
        sc.get(q.text)
        sem_lat.append((time.perf_counter() - t0) * 1e3)

    nearest = [sc.nearest(q.text, v) for q, v in zip(stream, q_vecs)]
    total_cost = sum(call_cost(q)[0] for q in stream)
    llm_lat = float(np.mean([call_cost(q)[1] for q in stream]))

    def row(name, hits, false_hits, saved_cost, lookup_ms_p50, lookup_ms_p95, threshold=None):
        correct = hits - false_hits
        return {
            "strategy": name,
            "threshold": threshold,
            "hit_rate": hits / n,
            "correct_hit_rate": correct / n,
            "false_hit_rate": false_hits / n,
            "precision": correct / hits if hits else 1.0,
            "recall_of_reusable": correct / reusable,
            "cost_saved_pct": 100 * saved_cost / total_cost,
            "lookup_ms_p50": lookup_ms_p50,
            "lookup_ms_p95": lookup_ms_p95,
            "mean_latency_s_simulated": (1 - hits / n) * llm_lat + lookup_ms_p50 / 1e3,
        }

    rows = [
        row("no_cache", 0, 0, 0.0, 0.0, 0.0),
        row("exact", ex_hits, ex_false,
            sum(call_cost(q)[0] for q in stream if ex.get(q.text).hit), _pct(ex_lat, 50), _pct(ex_lat, 95)),
    ]
    for th in [round(x, 2) for x in np.arange(0.30, 0.96, 0.05)]:
        hits = false = 0
        saved = 0.0
        for q, (i, s) in zip(stream, nearest):
            if s >= th:
                hits += 1
                false += sc._vals[i] != q.canon
                saved += call_cost(q)[0]
        rows.append(row("semantic", hits, false, saved, _pct(sem_lat, 50), _pct(sem_lat, 95), th))

    data = {
        "meta": _meta(embedder=emb.name, seed=seed, n_seeds=len(seeds), n_queries=n, n_reusable=reusable,
                      kinds={k: sum(q.kind == k for q in stream) for k in ("exact_repeat", "paraphrase", "new")},
                      cost_model={"model": "large", **MODEL_TABLE["large"], "output_tokens": out_tokens,
                                  "system_prompt_tokens": SYSTEM_PROMPT_TOKENS},
                      total_cost_usd_no_cache=total_cost, embed_ms_per_text_batched=batch_embed_ms,
                      latency_note="lookup_ms is measured wall clock on the machine that ran it"),
        "rows": rows,
    }
    _save(out_dir, f"cache_{emb.name}", data)
    return data


# ------------------------------------------------------------------ router
def bench_router(out_dir: Path = Path("results"), seed: int = 11) -> dict:
    train, test = router_dataset(seed)
    clf = TierClassifier(seed=0).fit([x.text for x in train], [x.tier for x in train])

    class Fixed:
        def __init__(self, tier):
            self.tier = tier

        def route(self, text):
            from .router import Decision
            return Decision(self.tier, "fixed")

    strategies = {
        "always_large": Fixed("large"),
        "always_small": Fixed("small"),
        "rules_only": Router(None, use_rules=True),  # unmatched -> large
        "classifier_only": Router(clf, min_confidence=0.0, use_rules=False),
        "rules_plus_classifier": Router(clf, min_confidence=0.6, use_rules=True),
    }
    rows = []
    for name, r in strategies.items():
        rows.append(_eval_router(name, r, test))
    sweep = [_eval_router(f"rules_plus_classifier@{c}", Router(clf, min_confidence=c), test)
             for c in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    data = {
        "meta": _meta(seed=seed, n_train=len(train), n_test=len(test), model_table=MODEL_TABLE,
                      output_tokens_by_true_tier=OUTPUT_TOKENS, system_prompt_tokens=SYSTEM_PROMPT_TOKENS,
                      note="Model calls are simulated from model_table. Routing decisions and router overhead are real."),
        "rows": rows,
        "confidence_sweep": sweep,
    }
    _save(out_dir, "router", data)
    return data


def _eval_router(name, router, test) -> dict:
    correct = success = 0
    costs, lats, overhead, stages = [], [], [], {}
    for x in test:
        t0 = time.perf_counter()
        d = router.route(x.text)
        overhead.append((time.perf_counter() - t0) * 1e3)
        stages[d.stage] = stages.get(d.stage, 0) + 1
        correct += d.tier == x.tier
        success += TIER_RANK[d.tier] >= TIER_RANK[x.tier]
        c, lat = simulated_call(d.tier, count_tokens(x.text) + SYSTEM_PROMPT_TOKENS, OUTPUT_TOKENS[x.tier])
        costs.append(c)
        lats.append(lat)
    n = len(test)
    return {
        "strategy": name,
        "routing_accuracy": correct / n,
        "task_success": success / n,
        "mean_cost_usd_per_1k": 1000 * float(np.mean(costs)),
        "latency_s_p50": _pct(lats, 50),
        "latency_s_p95": _pct(lats, 95),
        "router_overhead_ms_p50": _pct(overhead, 50),
        "stage_share": {k: v / n for k, v in sorted(stages.items())},
    }


# ------------------------------------------------------------------ memory
def bench_memory(embedder_kind: str = "hashing", out_dir: Path = Path("results"), seed: int = 5) -> dict:
    emb = get_embedder(embedder_kind)
    dialogues = memory_dataset(seed=seed)
    makers = {
        "full_history": lambda: FullHistoryMemory(),
        "sliding_window": lambda: SlidingWindowMemory(max_messages=12),
        "summary_buffer": lambda: SummaryBufferMemory(recent_messages=6, summary_budget=60),
        "vector_recall": lambda: VectorRecallMemory(emb, k=3, recent_messages=4),
    }
    distances = sorted({d.distance for d in dialogues})
    rows = []
    for name, make in makers.items():
        by_d = {d: {"n": 0, "correct": 0, "q_tokens": [], "turn_tokens": []} for d in distances}
        for dlg in dialogues:
            m = make()
            acc = by_d[dlg.distance]
            for t in dlg.turns:
                acc["turn_tokens"].append(count_tokens(m.context(t)) + count_tokens(t))
                m.add("user", t)
                m.add("assistant", ASSISTANT_REPLY)
            ctx = m.context(dlg.question)
            acc["n"] += 1
            acc["correct"] += dlg.answer.lower() in ctx.lower()
            acc["q_tokens"].append(count_tokens(ctx) + count_tokens(dlg.question))
        for d in distances:
            a = by_d[d]
            rows.append({
                "strategy": name, "distance": d, "n": a["n"], "recall": a["correct"] / a["n"],
                "prompt_tokens_at_question": float(np.mean(a["q_tokens"])),
                "mean_prompt_tokens_per_turn": float(np.mean(a["turn_tokens"])),
            })
    data = {
        "meta": _meta(embedder=emb.name, seed=seed, n_dialogues=len(dialogues), distances=distances,
                      settings={"sliding_window": "last 12 messages (6 turns)",
                                "summary_buffer": "last 6 messages + extractive summary <= 60 tokens",
                                "vector_recall": "top-3 similar user turns + last 4 messages"},
                      recall_definition="the fact's value string appears in the prompt context sent with the question"),
        "rows": rows,
    }
    _save(out_dir, f"memory_{emb.name}", data)
    return data


# --------------------------------------------------------------- resilience
RES_SETUP = {
    "n_requests": 2000,
    "gap_between_requests_s": 0.2,
    "primary": {"base_latency_s": 0.5, "jitter_s": 0.3, "error_rate": 0.10, "spike_rate": 0.05,
                "spike_s": 8.0, "outages": [[400.0, 520.0]]},
    "fallback": {"base_latency_s": 0.9, "jitter_s": 0.3, "error_rate": 0.02, "spike_rate": 0.01, "spike_s": 8.0},
    "rate_limit": {"rate_per_s": 5.0, "capacity": 10},
    "breaker": {"failure_threshold": 5, "reset_after_s": 5.0},
}
RES_POLICIES = {
    "no_retry": Policy(timeout_s=2.0, max_attempts=1),
    "retry": Policy(timeout_s=2.0, max_attempts=4),
    "retry_breaker_fallback": Policy(timeout_s=2.0, max_attempts=4, use_breaker=True, use_fallback=True),
    "no_retry_no_timeout": Policy(timeout_s=None, max_attempts=1),
}


def bench_resilience(out_dir: Path = Path("results"), seed: int = 3) -> dict:
    s = RES_SETUP
    rows = []
    for name, pol in RES_POLICIES.items():
        clock = SimClock()
        p = s["primary"]
        primary = FaultyProvider("primary", clock, seed=seed, outages=[tuple(o) for o in p["outages"]],
                                 **{k: v for k, v in p.items() if k != "outages"})
        fallback = FaultyProvider("fallback", clock, seed=seed + 1, **s["fallback"])
        limiter = TokenBucket(s["rate_limit"]["rate_per_s"], s["rate_limit"]["capacity"], clock)
        breaker = CircuitBreaker(clock, **s["breaker"]) if pol.use_breaker else None
        caller = ResilientCaller(primary, clock, pol, fallback=fallback, limiter=limiter, breaker=breaker, seed=seed)
        res = []
        for i in range(s["n_requests"]):
            res.append(caller.complete(f"request {i}"))
            clock.sleep(s["gap_between_requests_s"])
        lat = [r.latency_s for r in res]
        ok_lat = [r.latency_s for r in res if r.ok]
        rows.append({
            "strategy": name,
            "success_rate": sum(r.ok for r in res) / len(res),
            "latency_s_p50": _pct(lat, 50),
            "latency_s_p95": _pct(lat, 95),
            "latency_s_p99": _pct(lat, 99),
            "success_latency_s_p95": _pct(ok_lat, 95),
            "calls_per_request": (primary.calls + fallback.calls) / len(res),
            "primary_calls": primary.calls,
            "fallback_calls": fallback.calls,
            "served_by_fallback": sum(r.served_by == "fallback" for r in res) / len(res),
            "breaker_opened": breaker.times_opened if breaker else 0,
            "rate_limit_wait_s_total": limiter.waited_s,
            "sim_duration_s": clock.now(),
        })
    data = {"meta": _meta(seed=seed, setup=s, policies={k: vars(v) for k, v in RES_POLICIES.items()},
                          note="Simulated clock; every number is deterministic."), "rows": rows}
    _save(out_dir, "resilience", data)
    return data


# ------------------------------------------------------------------ report
def _f(x, nd=3):
    return f"{x:.{nd}f}"


def render_results(out_dir: Path = Path("results")) -> str:
    lines = ["# Results", "",
             "Generated by `python -m servepat.cli bench all` from the JSON files in this folder. "
             "Do not edit by hand.", ""]
    for p in sorted(out_dir.glob("cache_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        m = d["meta"]
        lines += [f"## Semantic cache ({m['embedder']} embedder)", "",
                  f"{m['n_seeds']} cached questions, {m['n_queries']} incoming queries "
                  f"({m['kinds']['exact_repeat']} exact repeats, {m['kinds']['paraphrase']} paraphrases, "
                  f"{m['kinds']['new']} new questions, most of them near-duplicates with a different entity). "
                  f"{m['n_reusable']} queries could be answered correctly from the cache.", "",
                  "| strategy | threshold | hit rate | false-hit rate | precision | recall of reusable | cost saved % | lookup ms p50 | lookup ms p95 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in d["rows"]:
            th = "-" if r["threshold"] is None else f"{r['threshold']:.2f}"
            lines.append(f"| {r['strategy']} | {th} | {_f(r['hit_rate'])} | {_f(r['false_hit_rate'])} | "
                         f"{_f(r['precision'])} | {_f(r['recall_of_reusable'])} | {r['cost_saved_pct']:.1f} | "
                         f"{r['lookup_ms_p50']:.3f} | {r['lookup_ms_p95']:.3f} |")
        lines += ["", f"Cost model: every miss is one call to the simulated large model "
                  f"(${m['cost_model']['usd_per_1m_in']}/1M input, ${m['cost_model']['usd_per_1m_out']}/1M output, "
                  f"{m['cost_model']['output_tokens']} output tokens). Lookup latency is measured wall clock.", ""]
    p = out_dir / "router.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        m = d["meta"]
        lines += ["## Model router", "", f"{m['n_train']} training and {m['n_test']} test queries; "
                  "test phrasings come from templates the classifier never saw. "
                  "Model calls are simulated; the router is real.", "",
                  "| strategy | routing accuracy | task success | cost per 1k queries ($) | latency p50 s | latency p95 s | router overhead ms p50 |",
                  "|---|---|---|---|---|---|---|"]
        for r in d["rows"] + d["confidence_sweep"]:
            lines.append(f"| {r['strategy']} | {_f(r['routing_accuracy'])} | {_f(r['task_success'])} | "
                         f"{r['mean_cost_usd_per_1k']:.3f} | {r['latency_s_p50']:.2f} | {r['latency_s_p95']:.2f} | "
                         f"{r['router_overhead_ms_p50']:.3f} |")
        lines += ["", "Simulated model table:", "", "| tier | $/1M in | $/1M out | TTFT s | tokens/s |", "|---|---|---|---|---|"]
        for t, v in m["model_table"].items():
            lines.append(f"| {t} | {v['usd_per_1m_in']} | {v['usd_per_1m_out']} | {v['ttft_s']} | {v['tok_per_s']} |")
        lines.append("")
    for p in sorted(out_dir.glob("memory_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        m = d["meta"]
        lines += [f"## Conversation memory ({m['embedder']} embedder)", "",
                  f"{m['n_dialogues']} dialogues. Recall = {m['recall_definition']}.", "",
                  "| strategy | " + " | ".join(f"recall @{x}" for x in m["distances"]) + " | prompt tokens @48 | mean prompt tokens/turn @48 |",
                  "|---|" + "---|" * (len(m["distances"]) + 2)]
        strategies = list(dict.fromkeys(r["strategy"] for r in d["rows"]))
        for s in strategies:
            rs = [r for r in d["rows"] if r["strategy"] == s]
            last = rs[-1]
            lines.append(f"| {s} | " + " | ".join(_f(r["recall"], 2) for r in rs) +
                         f" | {last['prompt_tokens_at_question']:.0f} | {last['mean_prompt_tokens_per_turn']:.0f} |")
        lines += ["", "Settings: " + "; ".join(f"{k}: {v}" for k, v in m["settings"].items()) + ".", ""]
    p = out_dir / "resilience.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        s = d["meta"]["setup"]
        lines += ["## Resilience", "",
                  f"{s['n_requests']} requests against a fake provider with {s['primary']['error_rate']:.0%} errors, "
                  f"{s['primary']['spike_rate']:.0%} latency spikes of {s['primary']['spike_s']} s and a full outage "
                  f"from {s['primary']['outages'][0][0]:.0f} s to {s['primary']['outages'][0][1]:.0f} s (simulated clock). "
                  "Timeout 2 s, up to 4 attempts, full-jitter backoff, token bucket 5/s.", "",
                  "| strategy | success rate | latency p50 s | latency p95 s | latency p99 s | calls per request | served by fallback | breaker opened |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in d["rows"]:
            lines.append(f"| {r['strategy']} | {_f(r['success_rate'])} | {r['latency_s_p50']:.2f} | "
                         f"{r['latency_s_p95']:.2f} | {r['latency_s_p99']:.2f} | {r['calls_per_request']:.2f} | "
                         f"{_f(r['served_by_fallback'])} | {r['breaker_opened']} |")
        lines.append("")
    text = "\n".join(lines)
    (out_dir / "RESULTS.md").write_text(text, encoding="utf-8", newline=chr(10))
    return text


def bench_all(embedder_kind: str = "hashing", out_dir: Path = Path("results")) -> None:
    bench_cache(embedder_kind, out_dir)
    bench_router(out_dir)
    bench_memory(embedder_kind, out_dir)
    bench_resilience(out_dir)
    render_results(out_dir)
