# Speculative Agent Runtime (`specrt`)

> A drop-in, safety-gated latency runtime for open-weights agents on stock vLLM. It composes eager tool dispatch, annotation-and-policy-gated speculative tool execution, cache-stable context layout and concurrent tool execution, with framework adapters for the OpenAI Agents SDK and LangGraph. It contributes an independent, reproducible benchmark of when each mechanism pays off and when it does not, with a losslessness invariant verified by record/replay.

**Status:** Phase 1 (baseline loop, instrumentation, latency waterfall) in progress. See [`phases.md`](phases.md) for the full build plan.

## Mechanisms

| | Mechanism | Phase | Latency recovered |
|---|---|---|---|
| A | Eager (streaming) tool dispatch | 2 | ⟨TBM⟩ |
| B | Speculative tool execution (heuristic → learned) | 4–5 | ⟨TBM⟩ |
| C | Cache-stable context layout | 3 | ⟨TBM⟩ |
| D | Concurrent independent tool calls | 2 | ⟨TBM⟩ |

Every number in this repo is produced by a script in `analysis/` from result files. Until then it reads ⟨TBM⟩ (to be measured).

## Repository layout

```
src/specrt/       runtime package (llm client, loop, tools, telemetry, replay, runtime mechanisms)
bench/            resumable episode runner and run configs
analysis/         offline analysis and charts (the only source of published numbers)
deploy/           local observability stack, Kaggle, Modal and H100 job scripts
tests/            unit, replay and vLLM conformance tests
docs/             ADRs, pinned versions, per-phase verification log, prior art
```

## Development

```bash
uv sync            # create .venv with Python 3.12 and dev tools
uv run pytest      # unit + replay tests (no GPU needed)
uv run ruff check .
uv run mypy
```
