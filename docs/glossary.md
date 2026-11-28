# Glossary

Quick-reference definitions, grouped by phase. Each term is defined the first
time it appears in the implementation.

---

## Phase 1 — Baseline loop, instrumentation, waterfall

**asyncio** — Python's built-in library for writing concurrent code using
`async`/`await`. It runs an *event loop* that switches between tasks whenever
one is waiting (for a network response, a timer, etc.), so you can do multiple
things without threads.

**async def / await** — `async def` defines a *coroutine* (a function that can
pause). `await` pauses the coroutine until the thing it's waiting for finishes.
The event loop runs other coroutines during the pause.

**uv** — A fast Python package and project manager (written in Rust). Replaces
pip + pip-tools + virtualenv. `uv lock` resolves versions, `uv sync` installs
them.

**lockfile (uv.lock)** — A file recording the exact version of every dependency
and every dependency-of-a-dependency. Guarantees identical installs everywhere.

**pyproject.toml** — The standard Python project configuration file. Declares
dependencies, build settings, and tool configurations in one place.

**extras (optional dependencies)** — Groups of dependencies you can opt into.
`pip install specrt[bench]` installs the base package plus analysis tools.

**vLLM** — An open-source LLM serving engine. It takes a model, loads it onto
a GPU, and exposes an HTTP API compatible with OpenAI's chat API. Key features:
PagedAttention (efficient GPU memory), continuous batching (handles many
requests), automatic prefix caching (reuses computation for repeated prompts).

**OpenAI-compatible API** — An HTTP API that matches OpenAI's
`/chat/completions` endpoint format. Many LLM servers (vLLM, Ollama, etc.)
implement this, so the same client code works with all of them.

**streaming** — Instead of waiting for the entire model response, you receive it
token by token as it's generated. Each piece is called a *chunk*. This lets you
start processing (e.g., dispatching a tool call) before the full response is
done.

**tool calling / function calling** — The model outputs a structured request
to call a function (tool) instead of just text. The request has a function name
and JSON arguments. The framework calls the function, sends the result back,
and the model continues.

**tool-call parser** — A vLLM component that recognizes tool calls in the
model's output. Different models format tool calls differently (Hermes format,
Qwen format, etc.), so each needs a matching parser. Configured with
`--tool-call-parser <name>` when starting vLLM.

**Pydantic** — A Python library for data validation using type annotations.
You define a class with typed fields, and Pydantic validates that input data
matches the types. Also generates JSON Schema from the class definition.

**JSON Schema** — A standard format for describing the structure of JSON data.
Used here to tell the model what arguments each tool expects.

**OpenTelemetry (OTel)** — A vendor-neutral standard for telemetry
(tracing, metrics, logs). Adopted across the industry.

**trace** — A tree of related operations (spans) that together represent one
complete unit of work. In our case, one trace = one episode (task attempt).

**span** — A named, timed operation within a trace. Has a start time, end time,
a parent span, key-value attributes, and timestamped events. Example:
`chat gpt-4` spanning from request-sent to stream-closed.

**span attribute** — A key-value pair attached to a span. Example:
`gen_ai.usage.input_tokens = 1523`. Used for filtering and analysis.

**span event** — A timestamped point within a span (no duration). Example:
`specrt.tool_call.args_closed` at time T means "the arguments finished
streaming at T."

**exporter** — An OTel component that sends spans somewhere. We have two:
`JsonlSpanExporter` (writes to a file, always on) and `OTLPSpanExporter`
(sends to Jaeger, optional).

**SimpleSpanProcessor** — Exports each span immediately when it ends, not in
batches. Slower but durable — a killed process loses at most one span.

**JSONL (JSON Lines)** — A file format where each line is a complete JSON
object. Easy to append to, easy to parse line by line, works with `head`/`jq`.

**Prometheus** — A monitoring system that scrapes HTTP endpoints for metrics.
vLLM exposes `/metrics` with counters like `vllm:prefix_cache_hits_total`.

**Grafana** — A dashboarding tool that visualizes Prometheus metrics. Used for
live monitoring during multi-replica experiments (Phase 7).

**Jaeger** — A UI for browsing distributed traces. Used during development to
visually inspect span trees. Not the source of truth (ADR 0002).

**Docker Compose** — A tool for running multiple containers together. Our
compose file starts Jaeger, Prometheus, Grafana, and an OTel collector.

**TTFT (Time To First Token)** — Time from sending the request to receiving the
first token back. Includes network latency, queueing, and the *prefill* phase
(processing the input prompt).

**TPOT / ITL (Time Per Output Token / Inter-Token Latency)** — Average time
between consecutive output tokens during the *decode* phase.

**E2E (End-to-End)** — Total time from task start to final answer. The number
the user actually cares about.

**prefill** — The phase where the model processes all input tokens at once
(matrix multiplications over the full prompt). This is what makes long prompts
slow. Prefix caching skips prefill for tokens the server has seen before.

**decode** — The phase where the model generates output tokens one at a time.
Each token depends on all previous tokens.

**p50 / p95 / p99 (percentiles)** — p50 (median): half of values are below this.
p95: 95% are below. p99: 99% are below. p95 catches "most bad cases" without
being skewed by extreme outliers.

**critical path** — The chain of activities that determines total time. If you
make something faster and it's not on the critical path, E2E doesn't change.
If you make something on the critical path faster, E2E shrinks by that amount.

**episode** — One attempt at one task with one configuration (arm). The unit
of measurement and resumability.

**arm** — One configuration variant in a benchmark. Example: `serial` (no
optimizations), `+A` (eager dispatch on), `+A+D` (eager + concurrent).

**ADR (Architecture Decision Record)** — A short document capturing: we decided
X, because Y, and considered Z. Exists so future-you can understand why.

**prefix caching** — vLLM stores computed attention key/value tensors (KV cache)
and reuses them when a new request starts with the same tokens. This skips the
expensive prefill for the shared prefix. A single changed token invalidates
everything after it.

**KV cache** — The stored key and value tensors from the attention mechanism.
Computing these for the input prompt is the prefill step. Caching them lets
subsequent requests skip that computation.

**continuous batching** — vLLM's ability to add new requests to an in-progress
batch without waiting for current requests to finish. Improves GPU utilization.

**PagedAttention** — vLLM's memory management for the KV cache. Like virtual
memory in an OS: allocates GPU memory in fixed-size blocks on demand instead
of reserving the maximum upfront. Reduces waste.

**lognormal distribution** — A probability distribution where the logarithm of
the value is normally distributed. Common for latency: most values cluster
around a median, but occasional values are much higher (long tail). We use it
to make mock tool latency realistic.

**seeded RNG (Random Number Generator)** — An RNG initialized with a fixed
number (seed) so it produces the same sequence every time. Used so that the
"random" tool latencies are identical across benchmark arms for fairness.

**MCP (Model Context Protocol)** — A standard for tools (functions) that LLMs
can call. Defines annotations like `readOnlyHint` and `destructiveHint` that
describe tool safety properties.

**tool annotations** — Metadata on a tool describing its behavior: whether it
only reads data, whether it changes state, whether calling it twice does the
same thing (idempotent). Used to decide if speculative execution is safe.

**greedy decoding** — Generating text by always picking the most probable next
token (temperature=0). Reduces randomness in tool sequences, making benchmarks
more reproducible.
