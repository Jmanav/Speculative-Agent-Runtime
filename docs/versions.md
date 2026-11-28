# Pinned versions

Resolved via `uv lock` on 2026-11-13 (Phase 1, step 1.1).
The lockfile (`uv.lock`) is the authoritative source; this table is a human-readable summary.

## Core runtime

| Component | Pinned version | Date verified | What it does |
|---|---|---|---|
| Python | 3.12 | 2026-11-13 | Language runtime |
| openai | 1.109.1 | 2026-11-13 | Async HTTP client for vLLM's OpenAI-compatible API |
| pydantic | 2.14.3 | 2026-11-13 | Tool argument schemas + JSON validation |
| pydantic-settings | 2.16.2 | 2026-11-13 | Config from env vars / files |
| opentelemetry-sdk | 1.45.2 | 2026-11-13 | Tracing: spans, traces, exporters |
| opentelemetry-exporter-otlp-proto-grpc | 1.45.2 | 2026-11-13 | Send spans to Jaeger/collectors |
| opentelemetry-semantic-conventions | 0.66b2 | 2026-11-13 | Standard attribute names (gen_ai.*) |
| pyyaml | 6.0.3 | 2026-11-13 | Read YAML config files |
| httpx | 0.28.1 | 2026-11-13 | Scrape vLLM /metrics endpoint |

## Benchmark and analysis (`[bench]` extra)

| Component | Pinned version | Date verified | What it does |
|---|---|---|---|
| pandas | 2.3.3 | 2026-11-13 | DataFrames for span/chunk analysis |
| matplotlib | 3.11.2 | 2026-11-13 | Static charts (waterfall, aggregate) |
| plotly | 6.9.0 | 2026-11-13 | Interactive HTML charts |

## Dev tools (`[dev]` group)

| Component | Pinned version | Date verified | What it does |
|---|---|---|---|
| pytest | 9.2.0 | 2026-11-13 | Test runner |
| ruff | 0.17.5 | 2026-11-13 | Linter + formatter |
| mypy | 2.4.1 | 2026-11-13 | Static type checker |

## Infrastructure (not in lockfile — installed separately on GPU machines)

| Component | Pinned version | Date verified | Notes |
|---|---|---|---|
| uv | 0.11.2 | 2026-11-12 | Package manager |
| vLLM | 0.10.2 | 2026-11-28 | Kaggle dev server, V1 engine. Source: `env.json` and server log of Kaggle run `1795840182088998306`. |

## Kaggle dev serving environment (step 1.2)

Verified 2026-11-28 from `bench/results/1795840182088998306/env.json` and `vllm_server.log`.
This is the development tier only. Benchmark hardware is set by [ADR 0004](adr/0004-phase-1-benchmark-hardware.md).

| Component | Value |
|---|---|
| GPU | Tesla T4, 15360 MiB (2 visible to the node, `CUDA_VISIBLE_DEVICES=0`) |
| NVIDIA driver / CUDA (driver) | 580.178.04 / 13.0 |
| PyTorch | 2.8.0+cu128 |
| transformers | 4.55.4 |
| openai (server env) | 1.109.1 |
| Python (server env) | 3.12.3 |
| Model | `Qwen/Qwen3-4B-Instruct-2507` |
| Model and tokenizer revision | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| dtype | `half` (checkpoint is bf16; vLLM casts to fp16 because the T4 has no bf16) |
| Tool-call parser | `hermes` (`--enable-auto-tool-choice`) |
| Chat template | checkpoint default |
| Attention backend | FlexAttention (FlashAttention 2 needs compute capability ≥ 8.0; the T4 is 7.5) |
| Server flags | `--max-model-len 4096 --gpu-memory-utilization 0.9 --seed 42`; since run `1795873634202493672` also `--enable-prompt-tokens-details --generation-config vllm` |
| Prefix caching | On by default (`enable_prefix_caching=True` in `vllm:cache_config_info`) |

**Server environment install (Kaggle, verified 2026-11-28, run `1795873634202493672`).**
`python3 -m venv` fails on Kaggle (`ensurepip` errors), so the environment is built with uv:
`uv venv /tmp/specrt-t4 --python 3.12`, then
`uv pip install "vllm==0.10.2" "transformers==4.55.4" "openai==1.109.1" "pydantic-settings>=2.7,<3" wrapt`.
The `transformers` pin is required. An unpinned install resolved a newer `transformers`, and vLLM
0.10.2 then failed at startup with
`AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended` (run `1795873350557953943`).
`wrapt` silences an error from Kaggle's `sitecustomize`.

### vLLM metric names (verified on 0.10.2)

All five counters that step 1.6 scrapes exist under these exact names:
`vllm:prompt_tokens_total`, `vllm:generation_tokens_total`, `vllm:prefix_cache_queries_total`,
`vllm:prefix_cache_hits_total`, `vllm:num_preemptions_total`.
Duplicates with a `gpu_` prefix (`vllm:gpu_prefix_cache_*`) are also exposed; use the unprefixed names.

### Serving flags (verified on 0.10.2, run `1795873634202493672`)

- `--enable-prompt-tokens-details` is accepted (`'enable_prompt_tokens_details': True` in the server's non-default args). `usage.prompt_tokens_details.cached_tokens` is reported on the final stream chunk. **When no tokens are cached, vLLM leaves `prompt_tokens_details` out of the usage entirely**, as on a cold-cache first request. With this flag on, an absent value therefore means zero cached tokens, not "not reported".
- `--generation-config vllm` is accepted (`'generation_config': 'vllm'` in the non-default args). The warning that the checkpoint's `generation_config.json` overrides sampling defaults no longer appears.

## Notes

- Local verification on 2026-11-22 used Windows, CPython 3.12.13 and uv 0.11.2. The 14 runtime, benchmark and development package versions above matched both the lockfile and installed distribution metadata. The client constraint permits OpenAI SDK 1.x. The release used here is [1.109.1](https://pypi.org/project/openai/1.109.1/).
- Use `uv sync --locked --extra bench --group dev` from the directory containing `pyproject.toml` to install the analysis stack and development tools. The local package imports from `src/specrt`. The default results path, `bench/results`, is relative to the working directory. [uv locking and syncing](https://docs.astral.sh/uv/concepts/projects/sync/)
- The GPU server has a separate environment. The one-T4 dev probe from step 1.2 is recorded in the Kaggle section above. Wheel compatibility, supported flags and emitted tool-call chunks still need verification on the benchmark GPU. The first candidate and official benchmark hardware are recorded in [ADR 0004](adr/0004-phase-1-benchmark-hardware.md). [vLLM GPU installation](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)
- The installed OTel semantic-conventions package is 0.66b2. The GenAI names used in traces were verified against it in step 1.6; see "Semantic conventions" below.

## Semantic conventions (step 1.6)

Verified 2026-11-28 against the installed `opentelemetry-semantic-conventions` 0.66b2
(`opentelemetry.semconv._incubating.attributes.gen_ai_attributes`). `src/specrt/telemetry/semconv.py`
writes these names as literals; `tests/unit/test_telemetry.py::test_gen_ai_names_match_the_installed_semconv_package`
checks each one against the package, so an upgrade that renames one fails the test.

| Constant in `semconv.py` | Name | Present in 0.66b2 |
|---|---|---|
| `GEN_AI_OPERATION_NAME` | `gen_ai.operation.name` (value `chat` = `GenAiOperationNameValues.CHAT`) | yes |
| `GEN_AI_REQUEST_MODEL` | `gen_ai.request.model` | yes |
| `GEN_AI_REQUEST_TEMPERATURE` | `gen_ai.request.temperature` | yes |
| `GEN_AI_USAGE_INPUT_TOKENS` | `gen_ai.usage.input_tokens` | yes |
| `GEN_AI_USAGE_OUTPUT_TOKENS` | `gen_ai.usage.output_tokens` | yes |
| `GEN_AI_RESPONSE_FINISH_REASONS` | `gen_ai.response.finish_reasons` | yes |
| `GEN_AI_TOOL_NAME` | `gen_ai.tool.name` | yes |
| `GEN_AI_TOOL_CALL_ID` | `gen_ai.tool.call.id` | yes |
| `GEN_AI_TOOL_TYPE` | `gen_ai.tool.type` (value `function`) | yes |
| `SERVICE_NAME` | `service.name` (stable `service_attributes`) | yes |

The span name prefix `execute_tool` matches `GenAiOperationNameValues.EXECUTE_TOOL`.

In 0.66b2 every `gen_ai.*` constant carries the docstring "Deprecated: Moved to the OpenTelemetry
GenAI semantic conventions repository". The names and values are unchanged; only their home moved.
Recheck the names there before upgrading.

Cached prompt tokens go in `specrt.llm.cached_tokens`, as `phases.md` §1.6 specifies, even though 0.66b2 also
defines `gen_ai.usage.cache_read.input_tokens`.
