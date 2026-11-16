"""Command line: python -m servepat.cli bench {all,cache,router,memory,resilience}"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import bench


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="servepat", description="LLM serving pattern benchmarks")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench", help="run benchmarks and write results/")
    b.add_argument("which", choices=["all", "cache", "router", "memory", "resilience"])
    b.add_argument("--embedder", default="hashing", choices=["hashing", "minilm", "auto"],
                   help="hashing runs offline; minilm needs sentence-transformers")
    b.add_argument("--out", default="results", type=Path)
    sub.add_parser("report", help="rebuild results/RESULTS.md from JSON").add_argument("--out", default="results", type=Path)
    a = ap.parse_args(argv)

    if a.cmd == "report":
        print(bench.render_results(a.out))
        return 0
    if a.which == "all":
        bench.bench_all(a.embedder, a.out)
    elif a.which == "cache":
        bench.bench_cache(a.embedder, a.out)
    elif a.which == "router":
        bench.bench_router(a.out)
    elif a.which == "memory":
        bench.bench_memory(a.embedder, a.out)
    else:
        bench.bench_resilience(a.out)
    print(bench.render_results(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
