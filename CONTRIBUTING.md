# Contributing

Thanks for taking a look. Changes are judged on whether they keep the repo clear, offline and honest about its numbers.

## Ground rules

1. **Everything runs offline.** Tests and the default benchmarks must pass with no network and no API keys.
2. **Numbers come from results.** Any number in a doc must be in a `results/*.json` file written by the benchmarks. If you change code that affects results, rerun `python -m servepat.cli bench all` and commit the new JSON and `RESULTS.md` with the change.
3. **Say what is simulated.** If a benchmark uses simulated costs, latencies or faults, the parameters live in code and are listed in the docs.
4. **Seeds stay fixed.** New data generators take a seed argument.
5. **No secrets.** Provider settings come from environment variables only.

## Set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Adding a pattern

1. Code in `src/servepat/<pattern>.py`.
2. A seeded dataset in `datasets.py`.
3. A `bench_<pattern>` function in `bench.py` that writes JSON, and a section in `render_results`.
4. Unit tests and a line in the smoke test.
5. A doc in `docs/` with the results table and what you read from it.
