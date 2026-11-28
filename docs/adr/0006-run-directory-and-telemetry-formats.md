# 0006: Run directory, clock and file formats (Phase 1 contract)

- **Status:** accepted
- **Date:** 2026-11-28
- **Phase:** 1 (steps 1.6–1.9)

## Context

Steps 1.6 (telemetry), 1.7 (analysis), 1.8 (runner) and 1.9 (replay) write and read the same
files and are built in parallel. `phases.md` fixes the span table and the run directory, but not
the exact line schemas, the clock mapping into OpenTelemetry, or the cassette format. Every later
phase is measured with these files, so they must be pinned once.

## Decision

### Clock

- Each episode takes `origin_ns = time.perf_counter_ns()` and `wall_origin_ns = time.time_ns()`
  at the same moment, when the runner starts the episode.
- Every timestamp written by specrt is **monotonic** (`perf_counter_ns`). Files store it
  **relative to `origin_ns`**, in integer nanoseconds.
- OpenTelemetry needs epoch nanoseconds, so spans are created with explicit
  `start_time` / `end_time = wall_origin_ns + (perf_counter_ns() - origin_ns)`. The default wall
  clock is never used, so NTP steps cannot distort durations.

### Span emission (deviation from `phases.md` §1.6, adopted after step 1.6)

The loop records lightweight pending spans in memory. `EpisodeTrace.finish()` runs after the
runner has taken the episode's end time. Only then does it create the OTel spans, with explicit
times, and export them through `SimpleSpanProcessor` → `JsonlSpanExporter`.

- *Why:* exporting live spans writes and flushes a line at every span end, which puts file
  I/O between tool calls and inside the measured E2E of the baseline.
- *Cost:* a killed job loses the in-flight episode's spans, not just one span. That episode has
  no `episodes.jsonl` line, so analysis ignores it anyway.

### Run directory `bench/results/<run_id>/`

| File | Writer | Contents |
|---|---|---|
| `config.yaml` | runner | The resolved run config, as run |
| `env.json` | runner / launcher | Versions, GPU, server command, `source` provenance (see `deploy/kaggle/run_notebook.py`) |
| `episodes.jsonl` | runner | One summary line per finished episode. It is written **last** for that episode and fsynced. Its presence is what marks the episode complete. |
| `spans.jsonl` | `JsonlSpanExporter` | One line per span (schema below) |
| `chunks.jsonl` | `ChunkLog` | `{"episode_key", "turn_index", "chunk_index", "t_ns", "raw"}` (already implemented) |
| `vllm_metrics.jsonl` | runner | One line per episode: `{"episode_key", "before", "after", "delta", "valid_for_episode", "error"}` |
| `cassettes/<episode_key>.json` | recorder | Only when recording is enabled (schema below) |

Analysis keeps only rows whose `episode_key` has a line in `episodes.jsonl`, and drops
`warmup: true` episodes.

### `spans.jsonl` line

```json
{"name": "chat Qwen/Qwen3-4B-Instruct-2507", "kind": "CLIENT",
 "trace_id": "32 hex", "span_id": "16 hex", "parent_span_id": "16 hex or null",
 "episode_key": "…", "t_start_ns": 123, "t_end_ns": 456,
 "start_unix_ns": 1795…, "end_unix_ns": 1795…, "status": "UNSET|OK|ERROR",
 "attributes": {"gen_ai.operation.name": "chat"},
 "events": [{"name": "…", "t_ns": 200, "attributes": {}}],
 "resource": {"service.name": "specrt", "specrt.run_id": "…"}}
```

`episode_key` and the relative times are top-level on **every** line, including child spans.
Span names, kinds, parents and attributes follow the table in `phases.md` §1.6 exactly.
`agent.episode` is the root, and there is one trace per episode.

### `episodes.jsonl` line

The fields are `episode_key`, `run_id`, `arm`, `workload`, `task_id`, `repeat`, `seed`, `git_sha`
(source provenance: git SHA, or `src_sha256` when there is no git), `model`, `tool_call_parser`,
`latency_profile`, `latency_scale`, `concurrency_level`, `warmup`, `success`, `reasons`, `error`,
`stop_reason`, `n_turns`, `n_tool_calls`, `e2e_s`, `wall_origin_ns`, `turns` (per-turn records with
the same fields as `bench/loop_smoke.py`), `final_text`.

### Cassette `cassettes/<episode_key>.json`

```json
{"format": "specrt-cassette/1", "episode_key": "…",
 "meta": {"model": "…", "revision": "…", "dtype": "…", "gpu": "…", "vllm_version": "…",
          "parser": "…", "recorded_unix_ns": 0, "synthetic": false},
 "llm": [{"request": {"…canonical request body…"}, "chunks": [{"t_ns": 0, "raw": {}}]}],
 "tools": [{"name": "…", "arguments": "raw JSON string", "outcome": "ok", "content": {}}],
 "expected": {"final_text": "…", "span_shape": ["…"]}}
```

- The canonical request body is `json.dumps({model, messages, tools, temperature, seed, stream,
  stream_options}, sort_keys=True, separators=(",", ":"))`. The player matches it **strictly**.
- `meta` records dtype, GPU, vLLM version and model revision, because a cassette is only valid
  for those (see the phase log note on fp16 vs bf16).
- `synthetic: true` marks cassettes recorded from a fake model rather than a real server.

## Alternatives

- *OTel's default wall-clock span times:* simpler, but NTP adjustments can corrupt durations, and
  the times would not line up with `chunks.jsonl`.
- *A per-episode exporter:* breaks once episodes run concurrently (Phase 7). The trace ID, not
  global state, identifies the episode.
- *SQLite:* rejected in `phases.md` decision 7.

## Consequences

- Chunks and spans share one time axis per episode, so 1.7 derivations can join them directly.
- Every format change after Phase 1 needs a new ADR and a version bump in the cassette `format`.
