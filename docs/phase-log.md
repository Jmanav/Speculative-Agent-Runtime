# Phase log

Phase N+1 starts only after Phase N's "How to verify" checks pass and are recorded here.

Each entry: date, git SHA, pass/fail per check, links to result files, GPU hours spent (Kaggle quota is shared across Phases 1–5).

## Phase 1: Baseline loop, instrumentation, waterfall

| Date | SHA | Check | Result | Evidence |
|---|---|---|---|---|
| 2026-11-22 | `34ed5f2` + working tree | 1.1 local lock and pins | PASS | Windows, CPython 3.12.13, uv 0.11.2. `uv lock --check --offline` resolved 56 packages. See [versions](versions.md). |
| 2026-11-22 | `34ed5f2` + working tree | 1.1 fresh install from cached releases | PASS | In a new environment, `uv sync --locked --offline --extra bench --group dev` built specrt and installed 56 packages. Isolated Python imported specrt, pandas, matplotlib and plotly. `uv pip check` found all 56 compatible. The new interpreter ran all 5 package tests successfully in 3.03 s. |
| 2026-11-22 | `34ed5f2` + working tree | 1.1 local CPU checks | PASS | `python -m pytest -q -p no:cacheprovider` passed 5 package tests. Ruff lint passed, Ruff format checked 47 files, and mypy checked 29 source files. |
| 2026-11-22 | `34ed5f2` + working tree | 1.1 launcher log ownership | PASS | Windows smoke test with a mocked `Popen`: parent log stream closed after successful creation and after a simulated startup error. |
| 2026-11-22 | Kaggle SHA unverified | 1.2 development model selection | APPROVED | Manav approved Qwen3-4B-Instruct-2507 + hermes and starting Step 1.3. The serving pin and raw chunks await archive inspection. See [ADR 0003](adr/0003-model-selection.md) and the [hardware policy](adr/0004-phase-1-benchmark-hardware.md). |
| 2026-11-22 | `34ed5f2` + working tree | 1.2 offline probe scoring and launcher | PASS | Windows CPU, 15 suite tests passed with a workspace pytest temp directory. [Synthetic stream fixtures](../tests/unit/test_probe_stream.py) cover indexed fragments, incorrect IDs, malformed JSON, trailing text and transport metadata. [Mocked launch](../tests/unit/test_kaggle_probe.py) verified revision and device selection. Ruff checked 49 files for formatting and lint passed. |
| 2026-11-22 | Kaggle SHA unverified | 1.2 live five-prompt conformance smoke | PASS (user-reported console) | Kaggle run `1795343034636435022`, Qwen/Qwen3-4B-Instruct-2507 + hermes, max length 4096. All five fixed prompts passed and every call was classified incremental. The repeated transcript has the same run and output IDs. GPU model, serving versions and revision await inspection of `env.json`. |

| 2026-11-28 | Not recorded (`env.json` has no git SHA) | 1.2 live five-prompt conformance smoke, archived | PASS | Kaggle run `1795840182088998306`, one Tesla T4, vLLM 0.10.2, Qwen/Qwen3-4B-Instruct-2507 at revision `cdbee75f`, hermes, fp16. All five probes passed. Re-scoring from raw chunks with a separate ad hoc script agreed: every call arrived **incrementally** (arguments spread over several chunks), each with an ID and complete JSON arguments. Trailing text after a tool call streamed as content. Files: `bench/results/1795840182088998306/` (gitignored). Archive: `results (1).zip`, SHA-256 `19BB4E3A8CDCE54C807178278A06B27AFF97DAEA6E10AE13FDD0C4E79DFF0A65`. Versions in [versions](versions.md). |
| 2026-11-28 | Not recorded | 1.6 preview: metric names and token reconciliation | PASS | All five step 1.6 counter names exist on 0.10.2. Concurrency 1, no warmup: Σ `usage.prompt_tokens` over the five probes equals the `vllm:prompt_tokens_total` delta, Σ `usage.completion_tokens` equals the `vllm:generation_tokens_total` delta, and prefix-cache hits ≤ queries. |
| 2026-11-28 | — | 1.2 cached-token reporting | OPEN | `--enable-prompt-tokens-details` was not set, so `usage` has no `cached_tokens`. Prefix caching itself is on by default. |

The 22 Nov run (`1795343034636435022`) was never archived. The 28 Nov run above supersedes it as the step 1.2 evidence.

**GPU hours for step 1.2:** not tracked. The 28 Nov server ran for about 4 minutes, from the server log's first to last timestamp.

**GPU hours for step 1.1:** 0.
