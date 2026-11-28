# Learning Guide: Speculative Agent Runtime

Everything implemented in this project, explained from the ground up. Start at section 1 if you're new to async Python; skip ahead if you already know the basics.

---

## Table of Contents

1. [Python Fundamentals Used](#1-python-fundamentals-used)
2. [Project Structure & Packaging](#2-project-structure--packaging)
3. [Configuration Management](#3-configuration-management)
4. [Core Data Types](#4-core-data-types)
5. [The LLM Serving Layer (vLLM)](#5-the-llm-serving-layer-vllm)
6. [Streaming & the OpenAI-Compatible Client](#6-streaming--the-openai-compatible-client)
7. [Tool System: Registry, Latency Injection, Domains](#7-tool-system-registry-latency-injection-domains)
8. [The Baseline Agent Loop](#8-the-baseline-agent-loop)
9. [Telemetry & Observability](#9-telemetry--observability)
10. [Benchmarking Infrastructure](#10-benchmarking-infrastructure)
11. [Record/Replay Testing](#11-recordreplay-testing)
12. [Analysis Pipeline](#12-analysis-pipeline)
13. [Deployment: Kaggle, Modal, Docker Compose, H100](#13-deployment-kaggle-modal-docker-compose-h100)
14. [CI/CD with GitHub Actions](#14-cicd-with-github-actions)
15. [Architecture Decision Records](#15-architecture-decision-records)
16. [The Four Optimization Mechanisms (Roadmap)](#16-the-four-optimization-mechanisms-roadmap)
17. [Key Concepts for Interviews](#17-key-concepts-for-interviews)

---

## 1. Python Fundamentals Used

### 1.1 `asyncio` — Python's Concurrency Engine

asyncio is Python's built-in library for writing concurrent I/O-bound code. It's the foundation of this entire project because an agent loop is fundamentally an I/O orchestration problem: you're waiting for HTTP responses from the LLM, waiting for tool executions, and later you'll be doing both simultaneously.

**How it works — the event loop:**

```python
import asyncio

async def fetch_data():
    # "await" pauses THIS coroutine and lets others run
    await asyncio.sleep(1)  # simulates waiting for a network call
    return "data"

async def main():
    # Run two fetches concurrently — total time ~1s, not ~2s
    results = await asyncio.gather(fetch_data(), fetch_data())
    print(results)  # ["data", "data"]

asyncio.run(main())  # starts the event loop
```

The event loop is a single-threaded scheduler. When a coroutine hits `await`, it pauses and the event loop switches to another coroutine that's ready to run. This is cooperative multitasking — coroutines voluntarily yield control.

**Why asyncio and not threads?**
- No GIL (Global Interpreter Lock) issues — asyncio is single-threaded, so there's no shared-state race condition
- Explicit yield points (`await`) — you know exactly where context switches happen
- Cancellation — `task.cancel()` raises `CancelledError` at the next `await`, which is crucial for killing speculative work in later phases
- The OpenAI SDK and both target frameworks (Agents SDK, LangGraph) are all asyncio-native

**Key asyncio primitives we use or will use:**

| Primitive | What it does | Where we use it |
|---|---|---|
| `asyncio.run()` | Starts the event loop and runs a coroutine | Entry point for probes, benchmarks |
| `await` | Pauses until a coroutine/awaitable finishes | Every async call |
| `asyncio.gather()` | Runs multiple coroutines concurrently, waits for all | Phase 2: concurrent tool calls |
| `asyncio.create_task()` | Schedules a coroutine to run in the background | Phase 2: eager dispatch |
| `asyncio.Semaphore` | Limits how many coroutines run at once | Phase 2: concurrency cap |
| `asyncio.timeout()` | Cancels a coroutine if it takes too long | Phase 2: per-tool timeouts |
| `asyncio.Event` | A flag that coroutines can wait on | Signaling between stream parser and dispatcher |
| `asyncio.TaskGroup` | Structured concurrency (all tasks finish or all cancel) | Not used — we need partial-failure semantics |

**Why NOT `asyncio.TaskGroup`?** TaskGroup cancels all sibling tasks when one fails. In our agent loop, one tool timing out should NOT kill the other tools. We need per-call isolation with individual error handling.

### 1.2 `async def` / `await` — Coroutines

```python
# A regular function — runs to completion, blocks the thread
def get_data_sync():
    response = requests.get("http://...")  # blocks here
    return response.json()

# A coroutine — can pause at await points
async def get_data_async():
    response = await httpx.get("http://...")  # pauses here, other code runs
    return response.json()
```

A coroutine is a function that can pause and resume. When you call `async def foo()`, you get a coroutine object — it doesn't execute until you `await` it or schedule it as a task.

**`async for` — async iteration:**

```python
# The LLM streams tokens via an async iterator
async for chunk in stream:
    # Each chunk arrives as the model generates it
    # Between chunks, other coroutines can run
    process(chunk)
```

This is how we consume the streaming response from vLLM. Between chunks (while the model is generating the next token), the event loop can run other work — like checking if a tool call's arguments have closed.

### 1.3 `from __future__ import annotations`

Every Python file in this project starts with this import. It makes all type annotations "lazy" — they're stored as strings and only evaluated when needed. Two benefits:
- Forward references work (you can reference a class before it's defined)
- Slight startup speedup (annotations aren't evaluated at import time)

### 1.4 Dataclasses

```python
from dataclasses import dataclass, field

@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str
    index: int
```

`@dataclass` auto-generates `__init__`, `__repr__`, `__eq__` and other methods from your field annotations. `frozen=True` makes instances immutable — fields can't be changed after creation. This prevents accidental mutation and lets instances be used as dict keys or set members.

**Why dataclasses and not Pydantic models for internal types?**
Pydantic validates input data. Our internal records (ToolCall, TurnRecord, EpisodeRecord) are created by our own code — there's no untrusted input to validate. Dataclasses are simpler and faster. Pydantic is reserved for external boundaries: tool arguments from the model, config from environment variables.

`field(default_factory=list)` is used because Python mutable defaults are shared between instances (the classic gotcha). `default_factory` creates a new list for each instance.

### 1.5 Enums (`StrEnum`)

```python
from enum import StrEnum

class ToolDispatch(StrEnum):
    POST_STREAM = "post_stream"
    EAGER = "eager"
    SPECULATIVE = "speculative"
```

`StrEnum` (Python 3.11+) makes enum members double as strings. `ToolDispatch.POST_STREAM == "post_stream"` is `True`. This matters because these values are serialized to JSON in span attributes and JSONL files — they need to be plain strings, not enum objects that break `json.dumps`.

### 1.6 Type Hints

```python
def sample(self, rng: Random) -> float: ...
content: Any                    # JSON-serializable, deliberately untyped
success: bool | None = None     # Optional — can be True, False, or None (not yet checked)
turns: list[TurnRecord] = field(default_factory=list)
```

The project uses `mypy --strict` on the `src/` directory. This catches type errors at development time — wrong argument types, missing return values, etc. Type hints also serve as documentation: `content: Any` tells you the field is deliberately untyped (it holds whatever the tool returns), while `success: bool | None` tells you it starts as `None` and gets filled later.

### 1.7 The `Path` Object

```python
from pathlib import Path

results_dir: Path = Path("bench/results")
output_file = output_dir / f"probe_{model}.jsonl"  # / operator joins paths
output_dir.mkdir(parents=True, exist_ok=True)       # create dirs recursively
```

`pathlib.Path` is the modern replacement for string-based file paths. The `/` operator joins path segments (instead of `os.path.join`), and methods like `.mkdir()`, `.exists()`, `.read_text()` replace scattered `os.*` calls.

---

## 2. Project Structure & Packaging

### 2.1 The `src/` Layout

```
src/specrt/          # the actual package
    __init__.py      # re-exports main types
    config.py        # SpecrtSettings
    types.py         # ToolCall, TurnRecord, etc.
    llm/             # LLM client + chunk logging
    loop/            # agent loops (serial baseline, later: runtime loop)
    tools/           # tool registry, latency model, domains
    telemetry/       # OTel spans, JSONL exporter, vLLM metrics
    replay/          # record/replay for CI
    runtime/         # Phase 2+: parser, scheduler, speculator, context
```

The `src/` layout (as opposed to putting `specrt/` at the repo root) is a Python packaging best practice. It prevents the source directory from being importable without installation — you can't accidentally `import specrt` from the repo root and bypass the build system.

### 2.2 `pyproject.toml` — The Project Definition

This single file replaces the old `setup.py`, `setup.cfg`, `requirements.txt`, and tool-specific config files. It defines everything about the project:

**Project metadata and dependencies:**

```toml
[project]
name = "specrt"
version = "0.0.0"
requires-python = ">=3.12,<3.13"

dependencies = [
    "openai>=1.59,<2",        # async HTTP client for vLLM
    "pydantic>=2.10,<3",      # tool schema validation
    "pydantic-settings>=2.7,<3",  # config from env vars
    "opentelemetry-sdk>=1.29,<2", # tracing
    # ... etc
]
```

Each dependency has a version constraint. `>=1.59,<2` means "at least 1.59, but less than 2.0". This prevents breaking changes from major version bumps while allowing patches.

**Optional dependencies (extras):**

```toml
[project.optional-dependencies]
bench = [
    "pandas>=2.2,<3",
    "matplotlib>=3.10,<4",
    "plotly>=6.0,<7",
]
```

Extras let users install only what they need. `pip install specrt` gets the core runtime. `pip install specrt[bench]` adds analysis tools. This keeps the core package light — you don't need matplotlib just to run the agent loop.

**Development tools (dependency group):**

```toml
[dependency-groups]
dev = [
    "pytest>=8",
    "ruff>=0.8",
    "mypy>=1.13",
]
```

Development tools that are never shipped with the package. `uv sync --group dev` installs them.

**Build system:**

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/specrt"]
```

Hatchling is a modern, fast build backend. It reads the `src/` layout and knows to package `src/specrt` as the `specrt` package.

**Tool configurations:**

```toml
[tool.ruff]
line-length = 100
target-version = "py312"

[tool.mypy]
python_version = "3.12"
strict = true
files = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests/unit", "tests/replay"]
```

All tools configured in one place. Ruff handles linting AND formatting (replacing black, isort, flake8, and pyflakes). mypy does strict type checking on `src/` only (not tests or scripts).

### 2.3 `uv` — The Package Manager

uv is a fast Python package and project manager written in Rust. It replaces pip, pip-tools, virtualenv, and poetry.

| Command | What it does |
|---|---|
| `uv sync` | Creates `.venv`, resolves dependencies, installs everything |
| `uv sync --extra bench` | Also installs bench dependencies |
| `uv sync --group dev` | Also installs dev tools |
| `uv lock` | Resolves all versions and writes `uv.lock` |
| `uv run pytest` | Runs pytest inside the managed virtualenv |

**The lockfile (`uv.lock`)** records the exact version of every dependency and every transitive dependency. It guarantees that `uv sync` on your laptop, in CI, and on the H100 all install the exact same versions. This is critical for benchmark reproducibility — a matplotlib upgrade shouldn't change your figures.

### 2.4 `__init__.py` — Package Initialization

```python
# src/specrt/__init__.py
__version__ = "0.0.0"

from specrt.config import SpecrtSettings
from specrt.types import (
    EpisodeRecord, ToolCall, ToolDispatch,
    ToolOutcome, ToolResult, TurnRecord,
)

__all__ = [
    "SpecrtSettings", "EpisodeRecord", "ToolCall",
    "ToolDispatch", "ToolOutcome", "ToolResult", "TurnRecord",
]
```

This file makes `src/specrt/` a Python package (importable with `import specrt`). The re-exports let users do `from specrt import ToolCall` instead of `from specrt.types import ToolCall`. `__all__` defines what `from specrt import *` exports (and helps tools understand the public API).

---

## 3. Configuration Management

### 3.1 Pydantic Settings

```python
from pydantic_settings import BaseSettings, SettingsConfigDict

class SpecrtSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SPECRT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    vllm_base_url: str = "http://localhost:8000/v1"
    model: str = "Qwen/Qwen3-4B"
    temperature: float = 0.0
    max_turns: int = 15
    otlp_enabled: bool = False
    results_dir: Path = Field(default=Path("bench/results"))
```

`pydantic-settings` extends Pydantic to load config from multiple sources in priority order:

1. **Constructor arguments** — `SpecrtSettings(model="gpt-4")` overrides everything
2. **Environment variables** — `SPECRT_MODEL=gpt-4` (the `SPECRT_` prefix is set by `env_prefix`)
3. **`.env` file** — same key format, read from disk
4. **Defaults** — the values in the class definition

**Why this matters:** On Kaggle, you set `SPECRT_MODEL` as an environment variable. On the H100, the job script exports different values. In tests, you pass constructor arguments. One class handles all three cases.

**Validation is automatic.** If someone sets `SPECRT_TEMPERATURE=hot`, Pydantic raises a validation error at startup ("value is not a valid float"), not when you first use `settings.temperature` deep in a benchmark run.

`extra="ignore"` means unknown environment variables (like `SPECRT_UNUSED=1`) are silently ignored instead of raising errors.

---

## 4. Core Data Types

The types in `src/specrt/types.py` are the data containers that flow through the entire system. Every span, every chunk log entry, and every analysis script works with these.

### 4.1 `ToolCall` — What the Model Asks For

```python
@dataclass(frozen=True)
class ToolCall:
    id: str          # "call_abc123" — unique ID from the model
    name: str        # "get_customer" — which tool to call
    arguments: str   # '{"email": "alice@example.com"}' — raw JSON
    index: int       # 0 = first call in this turn
```

`frozen=True` makes this immutable. Once the model says "call get_customer with these args," that fact never changes.

`arguments` is a raw JSON string, not a parsed dict. This is deliberate — the raw string is what the model generated and what gets logged. Parsing and validation happen at the dispatch boundary (when we actually call the tool).

### 4.2 `ToolResult` — What Happened

```python
@dataclass(frozen=True)
class ToolResult:
    call_id: str           # matches ToolCall.id
    name: str              # tool name (convenience copy)
    content: Any           # JSON-serializable result data
    outcome: ToolOutcome   # ok / error / timeout / cancelled
    dispatch: ToolDispatch # post_stream / eager / speculative
    duration_s: float      # wall-clock seconds
    speculative: bool = False
```

Every tool execution produces a result, regardless of whether it succeeded. The `outcome` field distinguishes between success, exceptions, timeouts, and cancellation (for speculative misses). The `dispatch` field records HOW the tool was called — this is how analysis knows whether eager dispatch or speculation was active.

### 4.3 `TurnRecord` — One LLM Call + Its Tools

```python
@dataclass
class TurnRecord:
    index: int
    tool_calls: list[ToolCall]
    tool_results: list[ToolResult]
    is_final: bool = False
    start_s: float = 0.0
    llm_end_s: float = 0.0
    end_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
```

A turn is one round trip: send messages to the model → receive response → execute tools → append results. The timing fields (`start_s`, `llm_end_s`, `end_s`) are relative to the episode start — this is the raw data for waterfall charts.

### 4.4 `EpisodeRecord` — One Complete Task Attempt

```python
@dataclass
class EpisodeRecord:
    key: str          # unique hash for deduplication
    arm: str          # "serial", "+A+D", "lg_default"
    workload: str     # "shopdesk", "tau2_airline"
    task_id: str
    repeat: int
    seed: int
    git_sha: str
    model: str
    turns: list[TurnRecord]
    success: bool | None = None
    n_turns: int = 0
    n_tool_calls: int = 0
    e2e_s: float = 0.0
    warmup: bool = False
```

The episode is the unit of everything:
- **Measurement:** each episode produces one row in the analysis
- **Resumability:** if a job dies mid-episode, the episode is discarded and re-run
- **Fairness:** the `key` hash ensures the same (task, arm, repeat) combination gets the same injected tool latencies across different arms

---

## 5. The LLM Serving Layer (vLLM)

### 5.1 What vLLM Does

vLLM is an open-source LLM serving engine. You give it a model (like Qwen3-4B), it loads the model weights onto a GPU, and it exposes an HTTP API that's compatible with OpenAI's API format. This means code written for the OpenAI API (`from openai import AsyncOpenAI`) works against vLLM with just a changed `base_url`.

**Key features:**

**PagedAttention** — GPU memory management for the KV cache (where the model stores computed attention values). Like virtual memory in an OS: allocates memory in fixed-size blocks on demand instead of reserving the maximum upfront. This lets vLLM serve more concurrent requests.

**Continuous batching** — New requests can join an in-progress batch without waiting for current requests to finish generating. Traditional batching waits for the longest response; continuous batching fills gaps as shorter requests complete.

**Automatic prefix caching** — When a new request starts with the same tokens as a previous one (same system prompt + same conversation history), vLLM reuses the cached KV values and skips the prefill computation. This is the mechanism that Phase 3 (cache-stable context layout) targets.

### 5.2 How an LLM Request Works

```
Client sends messages + tools → vLLM:
  1. QUEUE: wait for GPU time (depends on server load)
  2. PREFILL: process all input tokens at once (O(n²) attention)
     - If prefix cache hits, skip prefill for cached tokens
  3. DECODE: generate output tokens one at a time
     - Each new token depends on all previous tokens
     - This is the "streaming" part — each token can be sent immediately
  4. Return: finish_reason = "stop" (text) or "tool_calls"
```

**TTFT (Time To First Token)** = queue + prefill + first decode step. Long prompts mean slow TTFT because prefill processes every input token. Prefix caching makes repeat turns fast by skipping prefill for the shared prefix.

**TPOT (Time Per Output Token)** = average decode step time. Mostly constant regardless of prompt length (it depends on model size and GPU speed).

### 5.3 Tool-Call Parsing

Models format tool calls in different ways. Hermes format wraps them in special tags; Qwen uses XML. vLLM's `--tool-call-parser` option selects a parser that recognizes the model's format and converts it to the standard OpenAI `tool_calls` structure in the API response.

Different parsers stream differently:
- **Incremental:** argument fragments arrive token by token (best for eager dispatch)
- **Atomic per call:** arguments arrive in one chunk when the call closes
- **End of message:** all arguments arrive only when the entire response finishes (worst for eager dispatch)

The conformance probe (`tests/conformance/probe_stream.py`) tests which behavior a given (model, parser) pair exhibits. This is the Phase 2 [GATE] — if arguments don't stream, mechanism A has no benefit.

### 5.4 vLLM's Prometheus Metrics

vLLM exposes a `/metrics` endpoint with counters and histograms:

| Metric | What it measures |
|---|---|
| `vllm:prompt_tokens_total` | Total input tokens processed |
| `vllm:generation_tokens_total` | Total output tokens generated |
| `vllm:prefix_cache_queries_total` | How many token blocks were looked up |
| `vllm:prefix_cache_hits_total` | How many lookups found cached values |

The cache hit rate is `rate(hits) / rate(queries)`. Per-episode deltas (scrape before and after) are valid only at concurrency 1, because at higher concurrency other requests contribute to the counters.

---

## 6. Streaming & the OpenAI-Compatible Client

### 6.1 How Streaming Works

```python
from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

stream = await client.chat.completions.create(
    model="Qwen/Qwen3-4B",
    messages=[...],
    tools=[...],
    stream=True,
    stream_options={"include_usage": True},
    temperature=0,
    seed=42,
)

async for chunk in stream:
    # Each chunk is a ChatCompletionChunk object
    # chunk.choices[0].delta has the new content/tool_call fragment
    # chunk.choices[0].finish_reason is None until the end
    pass
```

With `stream=True`, the server sends the response token by token as Server-Sent Events (SSE). The `openai` library wraps this as an async iterator. Each chunk contains:
- `delta.content` — a text fragment (or None)
- `delta.tool_calls` — tool call fragments (index, id, function name, argument fragments)
- `finish_reason` — None until the response ends ("stop" for text, "tool_calls" for tool calls)

With `stream_options={"include_usage": True}`, the final chunk includes token counts (input tokens, output tokens, and potentially cached tokens).

### 6.2 The Conformance Probe (`tests/conformance/probe_stream.py`)

This is the first real implementation in the project. It answers a critical question: how does a given (model, parser) pair stream tool calls?

**The probes:**

| Probe | What it tests |
|---|---|
| `single_call` | "Look up customer alice@example.com" — does a basic tool call work? |
| `two_calls` | "Details on orders ORD-001 and ORD-002" — do multiple calls stream? |
| `three_calls` | "Look up orders ORD-001, ORD-002, and ORD-003" — scaling |
| `call_then_text` | "Look up alice@example.com and tell me a joke" — tool call + text after |
| `mixed_tools` | "Look up bob@example.com and search KB for refund policy" — different tools |

**How it works:**

1. Create an `AsyncOpenAI` client pointed at vLLM
2. For each probe, send the messages with `stream=True`
3. Record every chunk with `time.perf_counter_ns()` timestamps (monotonic, nanosecond resolution)
4. Accumulate tool call fragments: each chunk adds to the argument buffer for its tool call index
5. After the stream ends, classify how arguments arrived:
   - **incremental:** argument data came across multiple chunks
   - **atomic_per_call:** arguments came in exactly one chunk per call
   - **end_of_message:** all arguments arrived only at the `finish_reason` chunk
   - **broken:** no tool calls or errors

**The analysis logic:**

```python
# For each tool call index, track which chunks contained argument data
# If a tool call's arguments came in >1 chunk -> "incremental"
# If exactly 1 chunk -> "atomic"
# If all atomic calls' args arrived at the finish_reason chunk -> "end_of_message"
```

**Output:** a JSONL file with every probe result and a summary table showing the classification.

### 6.3 Chunk Recording

Every chunk from every LLM call is recorded with:
- `t_ns`: nanoseconds since the episode started (monotonic clock)
- `chunk_index`: position in the stream (0, 1, 2, ...)
- `content`: text fragment (if any)
- `tool_calls`: tool call fragments (if any)
- `finish_reason`: None until the end
- `usage`: token counts from the final chunk

This raw recording is the foundation for offline analysis. You can replay "what if we had dispatched at chunk k" without re-running the model.

**Why `time.perf_counter_ns()`?** It's the monotonic clock — it never goes backwards (unlike wall clock time, which adjusts for NTP sync). Nanosecond resolution is overkill for our timescales but costs nothing. All spans and chunks in one episode use the same clock origin, so they're comparable.

---

## 7. Tool System: Registry, Latency Injection, Domains

### 7.1 Tool Registry (`tools/registry.py`)

```python
@dataclass(frozen=True)
class ToolSpec:
    name: str
    args_model: type[BaseModel]    # Pydantic model for JSON Schema + validation
    fn: Callable[..., Awaitable[Any]]  # the async function to call
    annotations: ToolAnnotations   # MCP annotations (read_only, destructive, etc.)
    latency: LatencyProfile        # injected latency distribution
```

Every tool is a `ToolSpec` that bundles:
- **Schema generation:** `args_model` is a Pydantic model. Pydantic auto-generates JSON Schema from it, which we send to the LLM via `tools=`. The LLM uses this schema to know what arguments each tool expects.
- **Validation:** when the model returns arguments, `args_model.model_validate_json(args_str)` checks they match the schema before we call the function.
- **Execution:** `fn` is the async function. It takes validated arguments and returns a result.
- **Safety annotations:** MCP-standard hints (read-only, destructive, idempotent, open-world). These gate whether a tool is eligible for eager or speculative execution.
- **Latency profile:** how much artificial delay to inject.

### 7.2 Latency Injection (`tools/latency.py`)

Tool latency is the main independent variable in every benchmark sweep. Real APIs add noise you can't control, cost money, and hit rate limits. Mock tools with controlled latency are reproducible.

```python
class LatencyProfile:
    def sample(self, rng: Random) -> float:
        # Returns a duration in seconds
        ...
```

Three modes:
- **`const(ms)`**: always the same latency. Good for sweeps where you want a clean x-axis.
- **`lognormal(p50_ms, p95_ms)`**: realistic latency distribution. Most calls cluster around the median, but some are much slower (long tail). This is how real APIs behave.
- **`empirical(list_ms)`**: replay actual recorded latencies.

**The lognormal math:**

Given p50 (median) and p95, solve for the underlying normal distribution parameters μ and σ:
```
p50 = exp(μ)           → μ = ln(p50)
p95 = exp(μ + 1.645σ)  → σ = (ln(p95) - ln(p50)) / 1.645
```

(1.645 is the z-score for the 95th percentile of a normal distribution.)

**Seeded fairness:** The RNG seed is `hash(episode_key, call_index)`. This means the same task with the same tool calls gets the same injected latencies regardless of which arm is running. Without this, you'd be comparing arms that faced different tool latencies, and any measured difference might be noise, not a real optimization effect.

### 7.3 Synthetic Domain: ShopDesk

A simulated customer-support domain with in-memory state. No database, no network, no flakiness.

**Tools:**

| Tool | Arguments | Returns | Annotations |
|---|---|---|---|
| `get_customer(email)` | Customer email | Customer record | read-only |
| `list_orders(customer_id)` | Customer ID | List of orders | read-only |
| `get_order(order_id)` | Order ID | Order details | read-only |
| `get_shipment(tracking_id)` | Tracking ID | Shipment status | read-only |
| `search_kb(query)` | Search query | Knowledge base articles | read-only |
| `update_address(order_id, address)` | Order ID + new address | Confirmation | side-effecting, idempotent |
| `issue_refund(order_id, amount_cents)` | Order ID + amount | Refund confirmation | side-effecting, destructive |

The read-only vs side-effecting split matters for safety: read-only tools are safe for eager dispatch and speculation. Side-effecting tools need more care (what if the model's response is malformed and we already executed a refund?).

**Data generation (`data.py`)**: A seeded fixture generator creates customers, orders, shipments, and knowledge base articles. Seeded means the same seed always generates the same data, so benchmarks are reproducible.

**Task generation (`tasks.py`)**: ~60 templated customer requests from a seed. Templates range from simple (1 tool call) to complex (8+ tool calls, like "status of all my open orders"). Each task has a deterministic success checker — no LLM judge.

**Why deterministic success checking?** An LLM judge adds variance and cost. For read tasks, we check that required facts (IDs, amounts, statuses) appear in the final answer. For side-effecting tasks, we check the expected state diff. This is reliable and free.

---

## 8. The Baseline Agent Loop

### 8.1 How an Agent Loop Works

An agent loop is the core pattern for tool-using LLMs:

```
1. Build messages (system prompt + tool schemas + conversation history)
2. Send to LLM, get response
3. If response has tool calls:
   a. Execute each tool
   b. Append assistant message + tool results to history
   c. Go to step 1
4. If response is text: done (final answer)
```

### 8.2 The Serial Baseline (`loop/serial.py`)

The Phase 1 baseline loop is deliberately simple — no optimizations, no tricks:

1. Build messages: system prompt, tool schemas via `tools=`, full history
2. Stream the LLM call and wait for the **stream to end completely**
3. Run each tool call **sequentially** in index order (call 0, then call 1, then call 2...)
4. Append the assistant message and all tool results in index order
5. Repeat until no tool calls or `max_turns` is reached

**What makes it "serial":**
- Tool calls run one after another, even if they're independent
- No dispatching until the entire LLM response is complete
- No prefix-cache optimization

This is the weakest possible execution. Its only purpose is to be the reference for decomposing latency — "where does the time go?" — which the waterfall chart answers. Headline performance claims are made against framework defaults (LangGraph, Agents SDK), not this loop.

### 8.3 Why Framework-Free?

See ADR 0001. If the baseline ran inside LangGraph, its internal middleware, fan-out, tracing processors, and hidden retries would be timed inside a black box. The span design would be shaped by LangGraph's abstractions rather than the project's.

By writing the loop from scratch, we have full control over timing boundaries. Nothing runs that we didn't write. Framework baselines are added in Phase 2.

---

## 9. Telemetry & Observability

### 9.1 OpenTelemetry — The Tracing Standard

OpenTelemetry (OTel) is a vendor-neutral standard for telemetry. The project uses it for tracing — recording the timing and hierarchy of operations.

**Core concepts:**

**Trace** — A tree of related spans representing one unit of work. In our project, one trace = one episode (task attempt).

**Span** — A named, timed operation. Has:
- Start and end timestamps (nanoseconds)
- A parent span (forming the tree)
- Attributes (key-value pairs, like `gen_ai.usage.input_tokens = 1523`)
- Events (timestamped points within the span, like "arguments closed at time T")

**Our span tree for one episode:**

```
agent.episode
├── agent.turn (turn 0)
│   ├── agent.context_build
│   ├── chat {model}
│   │   ├── llm.ttft        (request sent → first token)
│   │   └── llm.decode      (first token → last token)
│   ├── execute_tool {get_customer}
│   ├── execute_tool {list_orders}
│   └── agent.append
├── agent.turn (turn 1)
│   ├── agent.context_build
│   ├── chat {model}
│   │   ├── llm.ttft
│   │   └── llm.decode
│   ├── execute_tool {get_order}
│   └── agent.append
└── agent.turn (turn 2, final)
    ├── agent.context_build
    └── chat {model}         (no tool calls → final answer)
```

### 9.2 Semantic Conventions (`telemetry/semconv.py`)

OTel defines standard attribute names for AI/GenAI operations. We use them where they exist and our own `specrt.*` namespace for everything else:

| Attribute | Standard | Meaning |
|---|---|---|
| `gen_ai.operation.name` | OTel GenAI | "chat" |
| `gen_ai.request.model` | OTel GenAI | "Qwen/Qwen3-4B" |
| `gen_ai.usage.input_tokens` | OTel GenAI | Input token count |
| `gen_ai.tool.name` | OTel GenAI | "get_customer" |
| `specrt.episode_key` | Ours | Unique episode hash |
| `specrt.llm.ttft_s` | Ours | Time to first token (seconds) |
| `specrt.tool.dispatch` | Ours | "post_stream", "eager", "speculative" |
| `specrt.tool.speculative` | Ours | True if speculated |

Standard names make traces readable in any OTel GenAI tool and signal that you know the ecosystem. The OTel GenAI semconv has "Development" status, so we pin a version in `semconv.py` and treat it as an internal mapping — if the standard changes, we update one file.

### 9.3 Dual Export Strategy

**JSONL exporter (always on):**

```python
# telemetry/jsonl_exporter.py
# Writes one JSON line per span to spans.jsonl
# Uses SimpleSpanProcessor → flushes immediately
# A killed process loses at most one in-flight span
```

This is the source of truth (ADR 0002). H100 jobs may have no collector and no network. The files are versionable, archivable, and reproducible. All analysis scripts read JSONL, never query a service.

**OTLP exporter (optional):**

```python
# Enabled by SPECRT_OTLP_ENABLED=true
# Sends spans to the OTel collector → Jaeger for interactive viewing
```

Jaeger is a UI for browsing traces. It's useful during development but it's NOT the source of truth — its data can disappear when a container restarts.

### 9.4 vLLM Metrics Scraping (`telemetry/vllm_metrics.py`)

Scrapes vLLM's `/metrics` Prometheus endpoint before and after each episode. Stores the deltas of key counters. This gives us server-side information that the client can't observe directly (like how many KV cache blocks were hit).

**Important:** per-episode deltas are only valid at concurrency 1. At higher concurrency, other requests contribute to the counters between our scrapes.

---

## 10. Benchmarking Infrastructure

### 10.1 The Resumable Runner (`bench/runner.py`)

The runner is designed around one constraint: GPU jobs get killed. Kaggle sessions idle out after 12 hours. H100 queue jobs have wall-time limits. Modal and RunPod sessions can end abruptly.

**Episode as the unit of resumability:**

Each episode (one task × one arm × one repeat) is independent and short. If a job dies mid-episode, the episode is simply discarded and re-run. There's no need to checkpoint mid-episode because agent state plus in-flight LLM requests aren't cleanly serializable.

**Resume logic:**

1. Read the `episodes.jsonl` file for completed episode keys
2. Skip any episode whose key is already in the file
3. For incomplete episodes (no summary line — the job died mid-run), the spans and chunks are ignored by `analysis/load.py`, which filters to completed keys only

**Durability:** After each completed episode, the summary line is flushed to disk with `os.fsync()`. This means a killed job loses at most one episode.

**Deadline awareness:**

```
--deadline-s N
# Before starting an episode:
#   if remaining_time > p95_episode_time × 1.5:
#     run it
#   else:
#     exit with code 3 ("requeue")
```

Exit code 3 tells the job scheduler to requeue the job. On resume, the runner picks up where it left off.

**SIGTERM handling:** Sets a stop flag. The current episode either finishes within the grace period or is abandoned (no summary line → not counted).

### 10.2 Episode Key: The Fairness Mechanism

```python
episode_key = sha256(canonical_json(arm_config) + task_id + repeat + git_sha_of_src)
```

The key serves three purposes:
1. **Deduplication:** the runner skips completed keys on resume
2. **Fairness:** the same (task, arm, repeat) always produces the same injected latencies (because the latency RNG is seeded by a hash derived from this key)
3. **Reproducibility:** the git SHA of `src/` is part of the key, so changing the code invalidates all results

### 10.3 Run Directory Layout

```
bench/results/<run_id>/
├── config.yaml        # the benchmark configuration
├── episodes.jsonl     # one summary line per completed episode
├── spans.jsonl        # OTel spans (source of truth)
├── chunks.jsonl       # raw streaming chunks with timestamps
├── vllm_metrics.jsonl # per-episode Prometheus counter deltas
└── env.json           # versions, GPU type, driver version
```

Everything needed to reproduce analysis is in one directory. The directory is gitignored (results can be large) but archived per run.

### 10.4 Benchmark Configs

```yaml
# bench/configs/p1_baseline_smoke.yaml
# Small model, few tasks, 1 repeat — for quick validation

# bench/configs/p1_baseline_main.yaml
# r >= 3 repeats per (task, arm) — for publishable results
```

YAML configs expand to a list of episodes. The runner iterates over them, skipping completed ones.

---

## 11. Record/Replay Testing

### 11.1 The Problem

CI can't call an LLM. There's no GPU, and model calls are slow and nondeterministic. But we need to test that the agent loop works correctly, that spans are emitted properly, and (in Phase 4) that speculation doesn't change the model's input.

### 11.2 The Solution: Cassettes

```python
# replay/interface.py
class Recorder(Protocol):
    def record_llm(self, request: ..., chunks: ...) -> None: ...
    def record_tool(self, name: str, args: ..., result: ...) -> None: ...

class Player(Protocol):
    # Strict matching: the request body must match exactly
    def play_llm(self, request: ...) -> AsyncIterator[...]: ...
    def play_tool(self, name: str, args: ...) -> Any: ...
```

**Recording:** During a real benchmark run (with a GPU), the recorder saves every LLM request/response and tool call/result to a cassette file.

**Replaying:** In CI (no GPU), the player replays the recorded responses. When the agent loop makes an LLM call, instead of hitting a real server, it gets the recorded response. When it calls a tool, it gets the recorded result.

**Strict matching:** The player checks that the request body matches exactly. If the agent loop produces different messages (because of a code change that breaks the prompt), the cassette fails. This is the foundation of the losslessness invariant in Phase 4 — if speculation changes the model's input, the cassette diverges.

### 11.3 Minimal Recorder (`replay/minimal.py`)

A simple implementation that stores one cassette file per episode. The companion library (an external project) will provide a more sophisticated implementation later; the minimal recorder bridges the gap.

---

## 12. Analysis Pipeline

### 12.1 Data Loading (`analysis/load.py`)

Reads `spans.jsonl`, `chunks.jsonl`, and `episodes.jsonl` into pandas DataFrames. Filters to completed episodes only (no partial data from killed runs).

### 12.2 Derived Timings (`analysis/derive.py`)

Works from `spans.jsonl` and `chunks.jsonl` to compute things the raw data doesn't contain directly:

**`args_closed[i]`** — the first chunk where accumulated argument fragments for tool call `i` parse as complete JSON:

```python
# Accumulate argument fragments per tool-call index
# Try json.loads() after each chunk
# First success = args_closed
# This is O(n²) but runs offline, so it's fine
```

This timestamp is critical for mechanism A (eager dispatch): it's the moment we COULD have started the tool, vs when we actually did (stream end).

**Critical-path attribution** — at each instant, assign time to exactly one category:

```
1. llm_ttft if a TTFT interval is active
2. else llm_decode if decode is active
3. else tool if any tool span is active
4. else client_overhead
```

This is a sweep of the timeline. Overlapped time counts once, under the higher-priority category. Under speculation, hidden tool time disappears from `tool` automatically — the tool ran in parallel with the LLM, so the LLM span was active at that instant, and LLM gets the credit.

**GPU-idle fraction** — the share of E2E with no `chat` span active. This is wasted GPU time that the runtime is paying for.

### 12.3 Opportunity Table (`analysis/opportunity.py`)

The key output of Phase 1. For each optimization mechanism, it computes the upper bound on how much time could be recovered, using only baseline data:

| Opportunity | How it's computed |
|---|---|
| **A: Eager dispatch** | Per turn: (decode end − args_closed) for calls that could start earlier, capped by tool duration |
| **D: Concurrency** | Per turn with ≥2 calls: (sum of tool durations − max tool duration) |
| **C: Cache** | Uncached prompt tokens per turn that were in the previous turn's prompt |
| **B: Speculation** | Critical-path tool time of read-only tools from turn 2+ |

This table decides what to build first and what each mechanism is worth. It's also the content of the first blog post ("here's where the time goes in a baseline agent, and here's how much each optimization could recover").

### 12.4 Waterfall Chart (`analysis/waterfall.py`)

A per-episode Gantt chart showing exactly where time was spent:

```
LLM:    [TTFT][====DECODE====]     [TTFT][===DECODE===]
         T1                          T2
Tools:        [get_customer]              [get_order]
              [list_orders ]
Client: [ctx]               [app]  [ctx]              [app]
Idle:   ....                 ....  ....                ....
```

Key design decisions:
- **Fixed lanes** (LLM, Tools, Speculative, Client, GPU Idle) — every phase's chart aligns
- **Hatched overlays** show "recoverable" time (time that mechanism A or D could save)
- **Color by category, not by arm** — arms are compared by stacking panels vertically with a shared x-axis
- **Colorblind-safe palette** defined once in `analysis/style.py`

### 12.5 Aggregate Chart (`analysis/aggregate.py`)

One horizontal stacked bar per arm, showing the median critical-path breakdown:

```
serial:       [  ttft  ][  decode  ][     tool     ][ oh ]
+A:           [  ttft  ][  decode  ][ tool (less!) ][ oh ]
+A+D:         [  ttft  ][  decode  ][tool][ oh ]
+A+D+C:       [ ttft  ][ decode ][ tool][ oh ]
```

Fixed arm order: `serial → framework-default → +A → +A+D → +C → +B.1 → +B.2 → all`. This chart, combined with the opportunity table, is the core results figure.

### 12.6 Chart Style (`analysis/style.py`)

A single fixed palette and category order used by all charts. One color per category (ttft, decode, tool, speculative, overhead, idle). Never color by arm. This ensures visual consistency across all phases and the final paper.

---

## 13. Deployment: Kaggle, Modal, Docker Compose, H100

### 13.1 Kaggle Deployment (`deploy/kaggle/run_notebook.py`)

Kaggle notebooks are the primary dev environment. They provide free GPU hours (T4/P100) but with constraints:
- 12-hour session limit
- No persistent background services between sessions
- Shared weekly GPU quota (~30 hours)

The script follows the pattern: **start vLLM → health-check → run task → stop vLLM**, all in one process:

```python
def main():
    proc = start_vllm()           # subprocess.Popen
    wait_for_health()             # poll /health every 5s
    run_probe() or run_bench()    # the actual work
    stop_vllm(proc)               # SIGTERM → SIGKILL fallback
```

**vLLM as a subprocess:** Kaggle doesn't support running two persistent services. So vLLM starts as a background process (`subprocess.Popen`) with logs redirected to a file. The main process polls `/health` until vLLM is ready, runs the benchmark, then kills vLLM.

**Process group handling:** `preexec_fn=os.setsid` starts vLLM in a new process group. `os.killpg()` kills the entire group, including any child processes vLLM might spawn. Without this, vLLM's workers would become orphans.

**Graceful shutdown:** Try SIGTERM first (15-second timeout), then SIGKILL. SIGTERM lets vLLM clean up GPU memory; SIGKILL is the fallback if it hangs.

### 13.2 Modal Deployment (`deploy/modal/app.py`)

Modal is a serverless GPU platform. The app starts vLLM and runs the benchmark runner. The key advantage: $30/month free compute, up to 10 concurrent GPUs. Used for Phases 2–5 ablations.

### 13.3 Docker Compose — Local Observability Stack (`deploy/compose/`)

```yaml
# docker-compose.yml starts:
# - OTel collector (receives spans, forwards to Jaeger)
# - Jaeger (trace viewer)
# - Prometheus (scrapes vLLM metrics)
# - Grafana (dashboards for live monitoring)
```

One `docker compose up` brings the whole stack up. The OTel collector config (`otel-collector.yaml`) receives spans from the runtime and forwards them to Jaeger. Prometheus config (`prometheus.yml`) scrapes vLLM's `/metrics` endpoint. Grafana has a pre-built dashboard (`grafana/dashboards/vllm.json`) showing vLLM KV cache metrics.

This stack is for local development and debugging. It's NOT used on the H100 (Docker may not be available on the shared cluster).

### 13.4 H100 Job Scripts (`deploy/h100/`)

The H100 is a shared college GPU. Jobs run through a queue scheduler with wall-time limits.

The job script follows the same pattern as Kaggle:

```bash
# job_bench.sh:
# 1. Start vLLM in the background
# 2. Poll /health
# 3. Run warmup episodes
# 4. Run bench/runner.py --deadline-s (job wall time - margin)
# 5. Stop vLLM
# 6. Requeue on exit code 3
```

**Apptainer** is the HPC container runtime (rootless, unlike Docker). College clusters rarely allow Docker, but Apptainer runs Singularity/OCI images without root.

---

## 14. CI/CD with GitHub Actions

### 14.1 The CI Workflow (`.github/workflows/ci.yml`)

```yaml
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6     # install uv
      - run: uv sync --locked            # install deps from lockfile
      - run: uv run ruff check .         # lint
      - run: uv run ruff format --check .  # format check
      - run: uv run mypy                 # type check
      - run: uv run pytest              # unit + replay tests
```

**No GPU, no model calls.** CI runs unit tests and replay tests only. The replay tests use recorded cassettes, so they verify correctness without any LLM access.

**`--locked`** ensures `uv sync` uses the exact lockfile versions. If someone adds a dependency but forgets to update the lockfile, CI fails.

**The pipeline:**
1. **Ruff lint:** catches common bugs, unused imports, style issues
2. **Ruff format:** checks code formatting (no auto-fix — just verify)
3. **Mypy:** strict type checking on `src/`
4. **Pytest:** runs `tests/unit/` and `tests/replay/`

### 14.2 What the Tests Cover

```python
# tests/unit/test_package.py
def test_version():
    assert isinstance(specrt.__version__, str)

def test_core_types_importable():
    # All types accessible from the top-level package
    assert specrt.ToolCall is not None

def test_settings_defaults():
    # Config loads with sensible defaults
    settings = specrt.SpecrtSettings()
    assert "localhost" in settings.vllm_base_url
```

These smoke tests verify that:
- The package imports correctly
- All core types are accessible
- Enum values match expectations
- Config loads without environment variables

---

## 15. Architecture Decision Records

ADRs capture "we decided X, because Y, and considered Z." They exist so future-you can understand why a choice was made without re-deriving the reasoning.

### ADR 0001: Framework-free Baseline Loop

**Decision:** Phase 1 uses a plain serial loop with no agent framework.

**Why:** Full control over timing boundaries. Framework internals (middleware, fan-out, tracing) are black boxes that would contaminate the baseline measurements.

**Alternative rejected:** Starting with LangGraph or the Agents SDK — their internal steps would be timed opaquely.

### ADR 0002: JSONL as Telemetry Source of Truth

**Decision:** Analysis reads only JSONL span files. Jaeger/Grafana are for interactive viewing only.

**Why:** Benchmark jobs run on preemptible environments that can die mid-run. Published figures must regenerate from files, not from a running service.

**Alternative rejected:** Querying Jaeger/Tempo — ties results to a service and loses data on crashes.

### ADR 0003: Model Selection (Pending)

**Decision:** To be filled after running the conformance probe.

**Criteria:** (1) Passes synthetic tool-calling suite, (2) streams tool calls correctly with a supported parser, (3) fits target GPU with KV cache headroom.

---

## 16. The Four Optimization Mechanisms (Roadmap)

These are not yet implemented (Phase 1 builds the measurement infrastructure), but understanding them is critical because the entire architecture is designed around measuring their effects.

### 16.1 Mechanism A — Eager (Streaming) Tool Dispatch

**The waste:** In the serial baseline, tools don't start until the entire LLM response finishes streaming. But tool call arguments often close (are complete, parseable JSON) long before the response ends — there might be more tool calls or text still being generated.

**The fix:** Start executing a tool as soon as its arguments close in the stream, while the rest of the response is still generating.

**The constraint:** Only safe for read-only tools. If the stream later fails and the caller retries the entire LLM call, an eagerly executed side effect (like a refund) would run twice.

### 16.2 Mechanism B — Speculative Tool Execution

**The waste:** Between turns, the GPU is idle while tools execute. The model has to wait for tool results before it can start the next response.

**The fix:** Predict what tool the model will call next (from pattern analysis of past traces) and execute it speculatively, in parallel with the next LLM call. If the prediction is correct, the result is already available when the model asks for it.

**The constraint:** Only safe for read-only tools that pass a policy check (MCP annotations + local allow-list). The speculative result must exactly match what the real call would return (canonical normalization). A miss just wastes compute.

**Three predictor tiers:**
- B.1: N-gram model from trace patterns (cheap, interpretable)
- B.2: LoRA-fine-tuned small model (more accurate, but adds GPU contention)
- B.3: Early-token prefetch (speculate as soon as the tool NAME streams, before args)

### 16.3 Mechanism C — Cache-Stable Context Layout

**The waste:** vLLM's prefix cache works by matching token sequences. If anything in the prompt changes (a timestamp, a reordered field, a different JSON serialization), every token after the change misses the cache, and the server re-computes the attention for the entire suffix.

**The fix:**
- Canonical JSON serialization everywhere (sorted keys, stable separators)
- Stable tool-list ordering
- Volatile content (timestamps, scratch memory) placed at the END of the prompt
- A prefix-stability checker that catches regressions

### 16.4 Mechanism D — Concurrent Independent Tool Calls

**The waste:** The serial baseline runs tools one at a time. If the model asks for three tool calls in one turn, they run sequentially even though they're independent (the model emitted them without seeing each other's results).

**The fix:** Run same-turn tool calls concurrently with `asyncio.gather()`. With semaphores for backpressure, timeouts per tool, and deterministic result ordering (append results in index order regardless of completion order).

**Note:** Both LangGraph and the Agents SDK already do this by default. The serial loop is a weak baseline for D — the real comparison is against framework defaults.

---

## 17. Key Concepts for Interviews

### 17.1 Why asyncio for an Agent Runtime?

"Agent latency is a scheduling problem over I/O waits, so the runtime is an asyncio scheduler. I use explicit cancellation and timeouts because speculative tasks have to be killable. Threads would need locks everywhere and make cancellation harder."

### 17.2 Why a Framework-Free Baseline?

"Full control over timing boundaries. Nothing runs that I didn't write. Framework internals are black boxes — LangGraph's middleware, the Agents SDK's tracing, hidden retries — and they'd contaminate the baseline. But the serial loop is a weak baseline. I compare against framework defaults for claims."

### 17.3 Why JSONL Over Jaeger/Tempo?

"H100 jobs get killed. I need results that survive crashes, are versionable, and reproducible. Every figure regenerates from JSONL files with `make figures`. Jaeger is for debugging; files are the source of truth."

### 17.4 Why Seeded Latency Injection?

"Tool latency is the main independent variable. Real APIs add uncontrollable noise, cost money, and hit rate limits. Seeded injection means the same (task, arm) always gets the same latencies, so measured differences are from the optimization, not from luck."

### 17.5 Why MCP Annotations Plus a Local Allow-List?

"The MCP spec explicitly says annotations are untrusted hints — a server can lie or change its schema. Annotations are necessary signal but not sufficient. The local policy adds: is the server identity trusted? Does the schema hash match what I pinned? Is this tool genuinely read-only? Default: deny."

### 17.6 Why Dual Export (JSONL + OTLP)?

"JSONL is always on — it works on Kaggle, Modal, H100, everywhere. No service dependency. OTLP is optional — it feeds Jaeger for interactive debugging during development. The two can drift; JSONL wins."

### 17.7 Critical Path Attribution

"I attribute E2E time to categories along the critical path. At each instant, exactly one category owns the time: LLM TTFT, LLM decode, tool execution, or client overhead. Overlap-based mechanisms (eager dispatch, speculation) show up as tool time disappearing from the critical path, not as faster tools."

### 17.8 Prefix Caching and Why One Token Matters

"vLLM hashes KV cache blocks by chaining: parent hash + block token IDs. An exact token-prefix match is required. One volatile token early in the prompt (like a timestamp) invalidates every block after it. That's why volatile content goes last and serialization is canonical."

### 17.9 Resumable Design for Preemptible Compute

"I designed the benchmark harness around preemptible compute: idempotent episodes, deadline-aware shutdown, append-only JSONL with fsync. A killed job loses at most one episode. On resume, the runner skips completed episode keys and reprocesses nothing."

### 17.10 Why Not an LLM Judge for Success Checking?

"An LLM judge adds variance (nondeterministic), cost (model calls per evaluation), and another dependency (what model? what prompt?). For read tasks, I check that required facts appear in the answer. For side-effecting tasks, I check the state diff. It's deterministic, free, and reliable."

---

## Appendix A: File-by-File Reference

| File | Phase | Purpose |
|---|---|---|
| `src/specrt/__init__.py` | 1.1 | Package init, re-exports main types |
| `src/specrt/types.py` | 1.1 | ToolCall, ToolResult, TurnRecord, EpisodeRecord |
| `src/specrt/config.py` | 1.1 | SpecrtSettings (pydantic-settings) |
| `src/specrt/llm/client.py` | 1.3 | AsyncOpenAI streaming wrapper with timestamps |
| `src/specrt/llm/chunklog.py` | 1.3 | Append chunk events to chunks.jsonl |
| `src/specrt/loop/serial.py` | 1.5 | Baseline serial agent loop |
| `src/specrt/tools/registry.py` | 1.4 | ToolSpec definition |
| `src/specrt/tools/latency.py` | 1.4 | LatencyProfile (const, lognormal, empirical) |
| `src/specrt/tools/domains/shopdesk/data.py` | 1.4 | Seeded fixture generator |
| `src/specrt/tools/domains/shopdesk/tools.py` | 1.4 | Tool implementations |
| `src/specrt/tools/domains/shopdesk/tasks.py` | 1.4 | Task generator + success checkers |
| `src/specrt/telemetry/semconv.py` | 1.6 | Attribute name constants (OTel + specrt) |
| `src/specrt/telemetry/tracing.py` | 1.6 | Tracer provider, dual exporters, span helpers |
| `src/specrt/telemetry/jsonl_exporter.py` | 1.6 | SpanExporter → spans.jsonl |
| `src/specrt/telemetry/vllm_metrics.py` | 1.6 | Scrape /metrics, per-episode deltas |
| `src/specrt/replay/interface.py` | 1.9 | Recorder/Player protocols |
| `src/specrt/replay/minimal.py` | 1.9 | Minimal cassette recorder |
| `src/specrt/runtime/` | 1.1 | Empty packages (stable imports for Phase 2+) |
| `bench/runner.py` | 1.8 | Resumable episode runner |
| `bench/configs/*.yaml` | 1.8 | Benchmark configurations |
| `analysis/load.py` | 1.7 | JSONL → pandas DataFrames |
| `analysis/derive.py` | 1.7 | args_closed, critical path, opportunities |
| `analysis/style.py` | 1.10 | Fixed palette + category order |
| `analysis/waterfall.py` | 1.10 | Per-episode latency waterfall charts |
| `analysis/aggregate.py` | 1.10 | Per-arm critical-path composition |
| `analysis/opportunity.py` | 1.7 | Opportunity table (A/B/C/D upper bounds) |
| `deploy/kaggle/run_notebook.py` | Compute | Start vLLM → health → run → stop |
| `deploy/modal/app.py` | Compute | Modal GPU app |
| `deploy/compose/` | 1.6 | Docker Compose observability stack |
| `tests/unit/test_package.py` | 1.1 | Smoke tests |
| `tests/conformance/probe_stream.py` | 1.2 | vLLM streaming conformance probe |
| `tests/conftest.py` | 1.1 | Shared pytest fixtures |
| `.github/workflows/ci.yml` | 1.1 | CI: lint, type-check, test |
| `docs/adr/` | 1.1 | Architecture Decision Records |
| `docs/versions.md` | 1.1 | Pinned dependency versions |
| `docs/phase-log.md` | 1.1 | Per-phase verification results |
| `docs/glossary.md` | 1.1 | Term definitions |

## Appendix B: Dependency Map

```
specrt (core)
├── openai          → AsyncOpenAI client for vLLM API
├── pydantic        → Tool argument schemas + validation
├── pydantic-settings → Config from env vars
├── opentelemetry-sdk → Tracing (spans, traces)
├── opentelemetry-exporter-otlp → Optional: send spans to Jaeger
├── pyyaml          → Read bench config + policy files
└── httpx           → Scrape vLLM /metrics

specrt[bench]
├── pandas          → DataFrames for analysis
├── matplotlib      → Static publication charts
└── plotly          → Interactive HTML charts

dev tools
├── pytest          → Test runner
├── ruff            → Linter + formatter
└── mypy            → Static type checker

infrastructure (not in lockfile)
├── uv              → Package manager
├── vLLM            → LLM serving engine (runs on GPU)
├── Docker Compose  → Local observability stack
└── GitHub Actions  → CI
```

## Appendix C: How Everything Connects (Data Flow)

```
User request
    ↓
[Agent Loop]  ←→  [vLLM Server]
    │                   │
    │ (messages)        │ (OpenAI-compatible API)
    │                   │
    ├── Chunk stream ──→ chunks.jsonl (raw recording)
    │                         ↓
    │                   [analysis/derive.py]  → args_closed, critical path
    │
    ├── OTel spans ───→ spans.jsonl (via JsonlSpanExporter)
    │                         ↓
    │                   [analysis/load.py]  → pandas DataFrames
    │                         ↓
    │                   [analysis/waterfall.py]  → SVG/PNG figures
    │                   [analysis/aggregate.py]  → stacked bar charts
    │                   [analysis/opportunity.py] → opportunity table
    │
    ├── Metrics ──────→ vllm_metrics.jsonl (scrape /metrics)
    │
    ├── Tool calls ──→ [Tool Registry]  → [ShopDesk tools] + latency injection
    │                         ↓
    │                   ToolResult (with timing)
    │
    └── Episode record → episodes.jsonl (summary per completed episode)
                              ↓
                        [bench/runner.py]  → resume from here on restart
```
# Step 1.3 practice (2026-11-23)

Keep one arrival-ordered record per SDK chunk, including role, finish and usage
chunks. Group tool-call fragments by index to assemble the assistant response.
Use the episode's monotonic origin for every receive timestamp. An interrupted
turn keeps the received records and reports failure. The learner owns
`collect_stream` in `src/specrt/llm/client.py`. Start with the text-only test in
`tests/unit/test_stream_client.py`, then handle interleaved calls and failures.

