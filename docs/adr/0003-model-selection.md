# 0003: Model selection (main + dev)

- **Status:** development model accepted on 2026-11-22. Benchmark model selection remains open.
- **Date:** 2026-11-13
- **Phase:** 1

Use `Qwen/Qwen3-4B-Instruct-2507` with the `hermes` tool parser for development. In Kaggle run `1795343034636435022`, the console reported five correct responses and incremental arguments across all five prompts. The raw capture and serving environment still await verification.

Evaluate a larger model for later performance benchmarking. Run the conformance probe again for the selected model and parser before comparing benchmark results.

## Context

The project needs two models:
- A **main model** for benchmark runs (fits on H100, good tool calling).
- A **dev model** for local/Kaggle testing (fits on T4 16 GB, fast iteration).

The model+parser pair must stream tool calls in a way that makes mechanism A
(eager dispatch) useful. The conformance probe (step 1.2) tests this.

Selection criteria from phases.md:
1. Passes the synthetic tool-calling suite at an acceptable success rate.
2. Streams tool calls correctly with a supported parser.
3. Fits the target GPU with room for the KV cache.

## Candidates tested

| Model | GPU | Parser | args_mode | Notes |
|---|---|---|---|---|
| Qwen/Qwen3-4B-Instruct-2507 | Kaggle, GPU pending metadata | hermes | incremental | User-reported five-prompt smoke passed. See [phase log](../phase-log.md) for the run ID and evidence status. |
| Qwen/Qwen3-4B | T4 16GB | hermes | ⟨TBM⟩ | |
| Qwen/Qwen3-4B | T4 16GB | qwen3_xml | ⟨TBM⟩ | |
| Qwen/Qwen3-1.7B | T4 16GB | hermes | ⟨TBM⟩ | Dev model candidate |
| *(add more rows as tested)* | | | | |

## Decision

⟨TBM — fill after running the probe⟩

- **Main model:** ⟨TBM⟩
- **Dev model:** ⟨TBM⟩
- **Parser:** ⟨TBM⟩

## Alternatives

⟨TBM — document what was tried and why each non-chosen option was rejected⟩

## Consequences

⟨TBM — document impact on max_model_len, GPU memory, and streaming behavior⟩
