import json
from pathlib import Path

from servepat import bench

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_bench_all_smoke(tmp_path):
    bench.bench_all("hashing", tmp_path)
    for name in ("cache_hashing", "router", "memory_hashing", "resilience"):
        assert json.loads((tmp_path / f"{name}.json").read_text())["rows"]
    text = (tmp_path / "RESULTS.md").read_text()
    for h in ("Semantic cache", "Model router", "Conversation memory", "Resilience"):
        assert h in text


def test_resilience_is_reproducible_and_ordered(tmp_path):
    a = bench.bench_resilience(tmp_path)["rows"]
    assert a == bench.bench_resilience(tmp_path)["rows"]
    by = {r["strategy"]: r for r in a}
    assert by["retry_breaker_fallback"]["success_rate"] >= by["retry"]["success_rate"] >= by["no_retry"]["success_rate"]


def test_committed_results_match_a_fresh_run(tmp_path):
    """Deterministic numbers in results/ must reproduce exactly (latency in ms is machine-dependent and skipped)."""
    keys = ("routing_accuracy", "task_success", "mean_cost_usd_per_1k", "latency_s_p50", "latency_s_p95")
    fresh = bench.bench_router(tmp_path)["rows"]
    committed = json.loads((RESULTS / "router.json").read_text())["rows"]
    assert [{k: r[k] for k in keys} for r in fresh] == [{k: r[k] for k in keys} for r in committed]

    assert bench.bench_resilience(tmp_path)["rows"] == json.loads((RESULTS / "resilience.json").read_text())["rows"]

    keys = ("hit_rate", "false_hit_rate", "precision", "recall_of_reusable", "cost_saved_pct")
    fresh = bench.bench_cache("hashing", tmp_path)["rows"]
    committed = json.loads((RESULTS / "cache_hashing.json").read_text())["rows"]
    assert [{k: r[k] for k in keys} for r in fresh] == [{k: r[k] for k in keys} for r in committed]

    fresh = bench.bench_memory("hashing", tmp_path)["rows"]
    assert fresh == json.loads((RESULTS / "memory_hashing.json").read_text())["rows"]
