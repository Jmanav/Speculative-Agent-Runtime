# specrt: the build-and-learn plan

**What this is:** the one plan for rebuilding specrt from scratch, by hand, and learning every concept it needs along the way.
**Blueprint:** `phases.md` (what to build and why). **This file:** the order to build it in, what to learn before each piece, and how you know a piece is done.
**No dates.** When a milestone is done, you start the next one.

---

## 1. Decisions this plan is built on (Dec 8, 2026)

| # | Decision | What it means in practice |
|---|---|---|
| 1 | **Rebuild from scratch** on the same branch (`phase-1`). Delete the old code, **keep the old tests**. | The old tests become your **answer key and spec**: they tell you what each module must do. They're parked and brought back one file at a time (§3). |
| 2 | **You write the code.** When you feel stuck, Claude writes that part. Then you review it and work out why you couldn't write it. | The "stuck protocol" (§2.3) makes every piece of Claude code a lesson, not a shortcut. |
| 3 | **No timelines.** | Milestones only. Each one has a clear "done" test. |
| 4 | **Cut Kubernetes. Keep fine-tuning.** | Phase 7 runs replicas as plain processes. Phase 5 (LoRA predictor) stays in full. |
| 5 | **A toy exercise before each piece**, in the `foundations` repo | You practice the concept on something tiny, then use it in specrt. |
| 6 | **Simplify where phases.md is overbuilt** | Dashboards, Docker Compose, H100 job scripts and Apptainer wait until a step actually needs them (§6). |
| 7 | **Fake model first** | Everything is built and tested offline against a scripted fake LLM. A real model (vLLM on Kaggle) comes in only when a milestone needs real behavior. |

---

## 2. How you work on every milestone

### 2.1 The loop (same every time)

1. **Read the milestone card** (§5): goal, concepts, toy, build, done-when.
2. **Learn:** read *only* the sources listed for this milestone's concepts. Stop reading once you can do the toy.
3. **Toy:** do the warm-up in `foundations/specrt-toys/<milestone>/`. Small, throwaway, no tests needed.
4. **Un-park** this milestone's old tests (§3.2). Read them first: they're the spec.
5. **Build** the specrt piece until the un-parked tests pass. Small commits as you go.
6. **Check "done"** (§2.2), then commit, push and tick the box in §5.

### 2.2 "Done" means all five, for every milestone

- [ ] The un-parked tests pass (`uv run pytest`)
- [ ] `uv run ruff check .` and `uv run mypy` are clean
- [ ] You can explain every line. Ask Claude: *"Quiz me on `<file>`: 5 questions, one at a time, don't explain."* Pass = **4/5**.
- [ ] Any code Claude wrote has a `stuck-log.md` entry (§2.3)
- [ ] 3 lines in `docs/learn/journal.md`: what I built, what I learned, what confused me

### 2.3 The stuck protocol (when Claude writes code)

Whenever you feel stuck, ask Claude for the code. Then, before you move on:
1. **Read every line** Claude wrote and add a comment above any line you couldn't have written.
2. **Log it** in `docs/learn/stuck-log.md`:
   `date · file/function · what I couldn't write · the concept I was missing · where I learned it`
3. **Next session, first 15 minutes:** close the file and re-type that piece from memory. If you can't, it goes back in the log.

The stuck log becomes your personal list of weak spots. Re-read it at the start of every phase.

### 2.4 Asking Claude for help (what to say)

| You want | Say |
|---|---|
| A concept explained | "Explain `<concept>` with a tiny example. Don't touch my code." |
| A hint | "I'm building `<thing>`. Give me one hint, not code." |
| Code (stuck) | "I'm stuck on `<function>`. Write it. I'll follow the stuck protocol." |
| A review | "Review this code I wrote. List problems, don't rewrite." |
| A quiz | "Quiz me on `<file>`: 5 questions, one at a time." |

---

## 3. One-time reset (do this first)

### 3.1 Save the old code, then delete it

Run these in the specrt repo on Windows (Git Bash or PowerShell). Check `git status` first, and commit or stash anything uncommitted.

```bash
git checkout phase-1
git pull
git status                                  # must be clean
git tag claude-reference-phase1             # old code stays viewable forever
git push origin claude-reference-phase1

# Park the old tests (pytest won't collect them; they're your answer key)
mkdir parked_tests
git mv tests/unit parked_tests/unit
git mv tests/replay parked_tests/replay
git mv tests/conftest.py parked_tests/conftest.py
git mv tests/fixtures parked_tests/fixtures

# Delete the old code
git rm -r src bench analysis deploy tests/conformance .github/workflows pyproject.toml uv.lock
git commit -m "Reset: delete Claude-written Phase 1 code, park old tests as the rebuild spec"
git push
```

**What stays:** `phases.md`, `docs/` (ADRs, phase-log, glossary, versions, prior-art), `README.md`, `learning.md`, `parked_tests/`.
**Seeing old code later** (only after you've tried yourself): `git show claude-reference-phase1:src/specrt/tools/registry.py`

### 3.2 Un-parking tests

When a milestone lists a test file, move it back:
```bash
git mv parked_tests/unit/test_latency.py tests/unit/test_latency.py
```
Read the test **before** you build: it tells you the names, arguments and behavior that are expected. If the plan simplifies a piece (§6), some tests in a file may be about deferred features. Mark those `@pytest.mark.skip(reason="deferred: <milestone>")` and un-skip them later.

### 3.3 Folders you create during the rebuild
```
docs/learn/journal.md        3 lines per milestone
docs/learn/stuck-log.md      every piece Claude wrote for you
foundations/specrt-toys/     all warm-up exercises (in the foundations repo)
```

---

## 4. The map

| Stage | What you build | Milestones | What you learn |
|---|---|---|---|
| **Phase 1** | A plain agent loop, the fake model, the streaming client, timing for everything, the first real-model run, charts | M1.1–M1.17 | Python packaging, classes, Pydantic, async basics, HTTP/streaming, agent loops, tracing, vLLM basics, pandas, matplotlib, CI |
| **Phase 2** | **A** eager dispatch + **D** concurrent tools, plus LangGraph / Agents SDK baselines | M2.1–M2.9 | State machines, asyncio in depth (tasks, cancellation, semaphores), LangGraph, OpenAI Agents SDK |
| **Phase 3** | **C** cache-friendly prompts + real workloads (τ²-bench, RAG with pgvector) | M3.1–M3.7 | KV/prefix cache, tokenization, chat templates, Docker basics, Postgres, embeddings, RAG |
| **Phase 4** | **B.1** speculation with an n-gram predictor + safety gate | M4.1–M4.9 | Probability, n-grams, calibration, safety policy design, property-based testing |
| **Phase 5** | **B.2** fine-tuned LoRA predictor + **B.3** early prefetch | M5.1–M5.7 | Fine-tuning (LoRA, TRL), datasets, train/eval hygiene, multi-LoRA serving |
| **Phase 6** | Adapters for Agents SDK + LangGraph, `pip install specrt` | M6.1–M6.6 | Adapter pattern, packaging, semver, releases, equivalence testing |
| **Phase 7** | Multi-replica routing + load sweeps (**no Kubernetes**) | M7.1–M7.5 | Load testing, routing, consistent hashing, confidence intervals |
| **Phase 8** | Final benchmark, arXiv report, launch | M8.1–M8.5 | Experiment design, statistics, reproducibility, technical writing |

Each phase ends with the **"How to verify this phase worked"** checks in `phases.md`, recorded in `docs/phase-log.md`.

---

## 5. Milestone cards

> **Format:** **Goal** · **Concepts** (+ where to learn them) · **Toy** (in `foundations/specrt-toys/`) · **Build** (specrt files) · **Un-park** (old tests) · **Done when** (on top of §2.2)

---

### PHASE 1: Baseline agent loop + measurement

#### ☐ M1.1 Project skeleton
- **Goal:** an empty `specrt` package that installs, imports and passes lint/type/test checks.
- **Concepts:** `pyproject.toml`, src layout, build backends (hatchling), dependency groups/extras, `uv sync`/`uv lock`, editable installs, `__init__.py`, `__version__`. *Learn:* uv "Working on projects"; Python Packaging User Guide "Packaging Python Projects"; your *Must Know - Week 1* PDF.
- **Toy:** already done (`foundations/` Week 1 toolkit). Re-read your notes.
- **Build:** `pyproject.toml` (copy *nothing*; write it from phases.md §0.5 and step 1.1), `src/specrt/__init__.py`, ruff + mypy + pytest config (`testpaths = ["tests/unit", "tests/replay"]`).
- **Un-park:** `test_package.py` (it will fail until M1.3, which is fine: skip the not-yet-built imports and un-skip them as you go).
- **Done when:** `uv sync` and `uv run pytest` run cleanly, and you can explain every line of `pyproject.toml`.

#### ☐ M1.2 Core types
- **Goal:** the data shapes everything else uses: `ToolCall`, `ToolResult`, `TurnRecord`, `EpisodeRecord`, `ToolDispatch`, `ToolOutcome`.
- **Concepts:** classes, `@dataclass(frozen=True)`, `field(default_factory=…)`, `StrEnum`, type hints (`X | None`, `list[...]`), immutability. *Learn:* Python tutorial Ch. 9; `dataclasses` docs; `enum` docs (StrEnum); *Fluent Python* Ch. 5.
- **Toy:** `Message` + `Conversation` classes (foundations Week 2 spec in `phase0.md`).
- **Build:** `src/specrt/types.py`. **Why is `ToolCall.arguments` a `str`?** Write your answer in the journal.
- **Un-park:** none directly (types are exercised by later tests). Re-enable the type imports in `test_package.py`.
- **Done when:** mypy strict passes on `types.py`.

#### ☐ M1.3 Settings
- **Goal:** load config (endpoint URL, model name, etc.) from environment variables and files.
- **Concepts:** Pydantic models, `pydantic-settings` `BaseSettings`, env vars, `.env` files, validation errors. *Learn:* Pydantic v2 "Models" + "Fields"; pydantic-settings docs.
- **Toy:** a 3-field settings class that reads `MY_APP_URL` from the environment; break it with a bad value.
- **Build:** `src/specrt/config.py` (`SpecrtSettings`).
- **Un-park:** finish re-enabling `test_package.py`.
- **Done when:** `test_package.py` passes fully.

#### ☐ M1.4 Seeded latency model
- **Goal:** mock tools sleep for a random but **reproducible** time: the same task and seed always give the same delays, whichever experiment arm runs.
- **Concepts:** `random.Random(seed)`, distributions (lognormal: why tool latencies are heavy-tailed), deriving seeds with a hash (why Python's `hash()` is unsafe across processes: PYTHONHASHSEED), `@property`. *Learn:* `random` docs; `hashlib` docs; ADR 0005; phases.md Phase 1 decision 6.
- **Toy:** draw 1,000 lognormal samples and print p50/p95; show that the same seed gives the same list in two separate processes.
- **Build:** `src/specrt/tools/latency.py` (`LatencyProfile`, `LatencyPlan`, `derive_seed`).
- **Un-park:** `test_latency.py`.
- **Done when:** tests pass, and you can explain why the draws must not depend on sampling order.

#### ☐ M1.5 Tool registry + executor
- **Goal:** register tools with schemas and run one tool call: look it up → validate its arguments → sleep the injected latency → run it → return a `ToolResult`.
- **Concepts:** functions as objects, `Callable`/`Awaitable` types, Pydantic `model_validate_json` + `model_json_schema`, custom exceptions, **first async**: `async def`, `await asyncio.sleep`, injecting `sleep`/`clock` for tests. *Learn:* Real Python asyncio walkthrough (first half); Pydantic "JSON" + "JSON Schema" pages.
- **Toy:** `foundations/toolkit/registry.py` (you have it) + one `async def` fake tool you run with `asyncio.run`.
- **Build:** `src/specrt/tools/registry.py` (`ToolAnnotations`, `ToolSpec`, `ToolRegistry`, `ToolExecutor`, `ToolError`). Read the module docstring rule from phases.md: **sleep before running the tool function**. Why?
- **Un-park:** `test_registry.py`.
- **Done when:** tests pass; you can explain why invalid arguments fail *without* sleeping.

#### ☐ M1.6 The ShopDesk domain (fake shop + tasks + success checker)
- **Goal:** a synthetic customer-support world: customers, orders and shipments; tools like `get_customer`, `list_orders`, `get_shipment`, `update_address`, `issue_refund`; task templates; and `check_success`.
- **Concepts:** designing test data, seeded generators, state diffs (did a write tool change the right thing?), **evals**: what a checker can and can't catch. *Learn:* phases.md step 1.4; ADR 0005.
- **Toy:** a 2-tool "library" domain (`find_book`, `borrow_book`) with 3 tasks and a checker.
- **Build:** `src/specrt/tools/domains/shopdesk/{data,tools,tasks}.py`.
- **Un-park:** `test_shopdesk.py`.
- **Done when:** for seed 0, all 60 reference solutions pass `check_success`, and the negative cases fail.

#### ☐ M1.7 The fake model (scripted, then oracle)
- **Goal:** a fake LLM that streams chunks shaped like vLLM/OpenAI's, so everything can be tested offline.
- **Concepts:** **async generators** (`async def` + `yield`, `async for`), the OpenAI chat-completions streaming chunk format (role chunk, tool-call deltas with `index`, finish chunk, usage chunk). *Learn:* Python docs on async generators; OpenAI API reference "Streaming" + "Function calling".
- **Toy:** an async generator that yields the words of a sentence with `await asyncio.sleep(0.05)` between them; consume it with `async for`.
- **Build:** first a tiny scripted fake (a list of canned responses), then `bench/fake_backend.py` (the oracle that replays each task's reference solution and groups same-tool calls into parallel calls).
- **Un-park:** nothing yet (used by M1.9's tests).
- **Done when:** the oracle streams a full task (tool calls → final answer) and you can describe one chunk field by field.

#### ☐ M1.8 Streaming client + chunk log
- **Goal:** call the model with `stream=True`, collect the text and per-index tool-call fragments, and timestamp every chunk to `chunks.jsonl`.
- **Concepts:** HTTP basics (status codes, headers, JSON bodies); **SSE** (`data:` lines); the OpenAI Python SDK `AsyncOpenAI`; **tool-call deltas keyed by `index`** (the exact thing mechanism A will exploit); `perf_counter_ns`; context managers (`__enter__`/`__exit__`) for the log file. *Learn:* MDN "Using server-sent events"; httpx docs (streaming); OpenAI SDK README (async + streaming); Python `with` statement / `contextlib`.
- **Toy:** **without the SDK:** parse a saved SSE text file with plain Python and reassemble one tool call's arguments by index. Then do the same with `httpx` against a local file server or a recorded fixture.
- **Build:** `src/specrt/llm/client.py` (`stream_chat`, `collect_stream`, `StreamResult`, `StreamFailure`), `src/specrt/llm/chunklog.py`.
- **Un-park:** `test_stream_client.py`, `test_chunklog.py`.
- **Done when:** tests pass; you can draw how argument fragments arrive across chunks.

#### ☐ M1.9 The serial agent loop
- **Goal:** the baseline: build messages → stream an LLM call → wait for the stream to end → run each tool call **one at a time, in index order** → append results → repeat until there are no tool calls or `max_turns`.
- **Concepts:** the agent loop; matching tool results by `tool_call_id`; error-as-observation (tool errors go back to the model); budgets (`max_turns`); why the baseline is deliberately serial. *Learn:* Anthropic "Building Effective Agents"; phases.md step 1.5 + decision 1; ADR 0001.
- **Toy:** a 60-line agent loop in `foundations` with your scripted fake model and two fake tools.
- **Build:** `src/specrt/loop/serial.py` **without telemetry first** (add the span hooks in M1.10).
- **Un-park:** `test_serial_loop.py`, `test_loop_smoke.py` (skip the telemetry-specific tests until M1.10).
- **Done when:** the oracle model passes all 6 smoke tasks through your loop.

#### ☐ M1.10 Telemetry: spans to JSONL
- **Goal:** every part of every turn is recorded as a span (episode → turn → chat → execute_tool), exported to `spans.jsonl`. This is the measurement contract for the whole project.
- **Concepts:** tracing (trace, span, parent/child, attributes, events), the OpenTelemetry SDK (tracer provider, span processors, exporters), OTel GenAI semantic conventions (`gen_ai.*` names), writing a custom exporter, thread locks. *Learn:* opentelemetry.io → Concepts → Traces; OTel Python "Getting started"; OTel GenAI semantic conventions page; ADR 0002, ADR 0006; phases.md decisions 2–5 and step 1.6.
- **Toy:** an OTel tracer with `ConsoleSpanExporter`; nest 3 spans and read the parent IDs.
- **Build:** `src/specrt/telemetry/{semconv,jsonl_exporter,tracing}.py`, then add span hooks to `serial.py`. **Simplified:** OTLP export / Jaeger is optional and off; JSONL is the only required output.
- **Un-park:** `test_jsonl_exporter.py`, `test_telemetry.py`, `test_span_tree.py`, and the telemetry tests skipped in M1.9.
- **Done when:** for a 13-episode oracle run, the span tree is complete with no orphans, and you can draw one episode's tree by hand from the JSONL.

#### ☐ M1.11 First real model on Kaggle + streaming conformance probe
- **Goal:** run vLLM on a Kaggle T4, send 5 fixed tool-calling prompts, and record exactly how the model + parser stream tool calls.
- **Concepts:** what vLLM is; the OpenAI-compatible server; tool parsers (`hermes`, etc.); **prefill vs decode, TTFT, TPOT**; GPU memory and fp16 vs bf16; starting a server as a subprocess and polling `/health`. *Learn:* vLLM docs: Quickstart (OpenAI-compatible server) + Tool calling; phases.md step 1.2 + "vLLM" and "Latency concepts"; ADR 0003, 0004; `docs/versions.md`.
- **Toy:** in a Kaggle notebook, start vLLM with a tiny model, `curl` one streamed chat completion, and read the raw chunks by eye.
- **Build:** `deploy/kaggle/run_notebook.py` (start vLLM → health check → run → stop), `tests/conformance/probe_stream.py`.
- **Un-park:** `test_kaggle_probe.py`, `test_probe_stream.py`.
- **Done when:** the 5-prompt probe passes, and the chunk logs are archived with their versions.
- **⚠ GATE: model task success.** The old run got **0 of 6** tasks right with Qwen3-4B (the model claimed a refund without calling the tool). Run the 6 smoke tasks with your loop. If success is still too low, decide: (a) a bigger model on a paid GPU (Modal/RunPod), (b) fix task wording + system prompt, or (c) b then a. Write `docs/adr/0007-dev-model-task-success.md` yourself, with your minimum success rate.

#### ☐ M1.12 vLLM metrics + token reconciliation
- **Goal:** scrape vLLM's `/metrics` before and after a run, and check that the tokens you counted equal the tokens the server counted.
- **Concepts:** Prometheus text format, counters vs gauges vs histograms, deltas; prefix-cache hit/query counters. *Learn:* prometheus.io "Data model" + "Metric types"; vLLM "Production Metrics" page.
- **Toy:** parse a saved `/metrics` text file (`parked_tests/fixtures/vllm_0.10.2_metrics_*.txt`) with plain Python and compute one counter's delta.
- **Build:** `src/specrt/telemetry/vllm_metrics.py`.
- **Un-park:** `test_vllm_metrics.py` + `fixtures/`.
- **Done when:** on a real Kaggle run at concurrency 1, Σ prompt tokens = the `vllm:prompt_tokens_total` delta (phases.md check 5).

#### ☐ M1.13 The resumable benchmark runner
- **Goal:** run many episodes from a YAML config; if the job is killed, resume without duplicates.
- **Concepts:** CLI arguments (`argparse`), YAML configs, the episode as the unit of work, append-only JSONL, idempotency, repairing a torn last line, exit codes, signals (SIGTERM vs SIGKILL), deadlines. *Learn:* `argparse` + `signal` docs; phases.md step 1.8 + decision 7.
- **Toy:** a script that "processes" 30 items, appending one JSONL line each; kill it twice with Ctrl+C; make it resume with exactly 30 lines.
- **Build:** `bench/runner.py`, `bench/configs/p1_baseline_smoke.yaml` (+ main), `src/specrt/provenance.py` (git SHA, versions).
- **Un-park:** `test_runner.py`, `test_runner_resume.py`.
- **Done when:** the kill-twice test gives exactly 30 summary lines; the SIGTERM tests run on Kaggle (Linux).

#### ☐ M1.14 Analysis: where did the time go?
- **Goal:** load the JSONL files, compute each episode's **critical path** (TTFT, decode, tool time, overhead), and build the **opportunity table** (how much time mechanisms A–D could recover).
- **Concepts:** pandas DataFrames, groupby, critical path on a timeline, p50/p95/p99 and why averages lie for latency. *Learn:* pandas "10 minutes to pandas"; phases.md step 1.7.
- **Toy:** given 5 hand-made intervals, compute the critical path and the p50/p95 by hand, then in pandas.
- **Build:** `analysis/{load,derive,opportunity}.py`.
- **Un-park:** `test_analysis_load.py`, `test_analysis_derive.py`, `test_analysis_opportunity.py`, `analysis_helpers.py`.
- **Done when:** the critical-path buckets sum to E2E within 1%; you can compute one episode's buckets by hand and match the script.

#### ☐ M1.15 Charts: the waterfall
- **Goal:** the latency waterfall for one episode, plus the aggregate bar chart (phases.md step 1.10 has the exact spec).
- **Concepts:** matplotlib (figure, axes, `barh`, hatching, annotations), colorblind-safe palettes, SVG/PNG export; Plotly HTML for hover. *Learn:* matplotlib "Quick start guide"; the Plotly express basics.
- **Toy:** a Gantt chart of 4 bars with matplotlib.
- **Build:** `analysis/{style,waterfall,aggregate}.py`.
- **Un-park:** none (there were no chart tests; add 1–2 smoke tests yourself).
- **Done when:** the waterfall renders for a 4+ turn episode with the hatched "A-recoverable" and "D-recoverable" overlays (check 7).

#### ☐ M1.16 Record/replay + CI
- **Goal:** record a real episode once (a "cassette") and replay it offline in CI, so tests never need a GPU.
- **Concepts:** record/replay testing, interfaces/Protocols, determinism; GitHub Actions (workflow, job, steps). *Learn:* phases.md step 1.9 + decision 8; GitHub Actions "Understanding GitHub Actions".
- **Toy:** record 3 function calls' outputs to JSON, then replay them in a test instead of calling the function.
- **Build:** `src/specrt/replay/{interface,minimal}.py`, cassettes, `.github/workflows/ci.yml` (ruff, mypy, pytest).
- **Un-park:** `test_replay.py`, `parked_tests/replay/` → `tests/replay/`.
- **Done when:** CI is green on GitHub with no GPU; a **real-model** cassette replays (not only the synthetic one).

#### ☐ M1.17 Baseline dataset + Phase 1 sign-off
- **Goal:** the baseline numbers every later phase is compared against.
- **Build/do:** run ≥3 latency profiles × r≥3 repeats on the benchmark GPU (the H100 if available, otherwise record "pending" per ADR 0004). Fill the opportunity table from data. Record checks 1–8 in `docs/phase-log.md`. Draft **post #1** ("Where does an agent's time go?"). Every number must come from `analysis/`.
- **Deferred pieces you may add now, if needed:** `deploy/h100/` job scripts (only when you have H100 access).
- **Done when:** all of phases.md's Phase 1 "How to verify" checks are recorded.

---

### PHASE 2: Eager dispatch (A) + concurrent tools (D) + framework baselines

#### ☐ M2.1 GATE: how does each model + parser stream tool calls?
- **Concepts:** parser behaviors (incremental / atomic-per-call / end-of-message / broken). *Learn:* phases.md §0.2-A, Phase 2 decision 1.
- **Build:** `tests/conformance/probe_matrix.py` → `docs/conformance.md`, also mining your Phase 1 chunk logs.
- **Done when:** the matrix is written; **stop and decide** whether mechanism A can help with your model.

#### ☐ M2.2 The closure detector (the core of mechanism A)
- **Goal:** feed JSON text chunk by chunk and know the exact character where the top-level object closes.
- **Concepts:** **state machines**, stacks (the valid-parentheses problem), string and escape states, Unicode; property-based testing with Hypothesis. *Learn:* phases.md Phase 2 "Incremental parsing" entry; Hypothesis "Quickstart".
- **Toy:** valid parentheses with a stack → then add string mode (`"..."` with `\"`) on toy strings.
- **Build:** `src/specrt/runtime/parser/closure.py` (`ClosureDetector.feed`, `.error`) + its tests, including a Hypothesis test that splits valid JSON at random positions.
- **Done when:** closure fires exactly at the final character for every split; mismatches set `error`.

#### ☐ M2.3 The stream parser
- **Build:** `runtime/parser/stream.py`: `ToolCallStreamParser` with a per-index buffer + detector, emitting `NameSeen`, `ArgsClosed`, `StreamEnded`, and the fallback closure signals (Phase 2 decision 4).
- **Concepts:** event-driven design; dataclass events. **Toy:** emit events from a hand-made list of chunk deltas.
- **Done when:** tests over your recorded Kaggle chunk logs emit `ArgsClosed` at the right chunk.

#### ☐ M2.4 Concurrent executor (mechanism D)
- **Goal:** run same-turn tool calls at the same time, safely.
- **Concepts:** **asyncio in depth**: `create_task`, `TaskGroup`, `ExceptionGroup`/`except*`, timeouts, cancellation (always re-raise `CancelledError`), `Semaphore` (global + per tool), deterministic result ordering. *Learn:* Python docs "Coroutines and Tasks" + "Synchronization Primitives"; *Fluent Python* Ch. 21.
- **Toy:** `foundations` Week 5 `aio/` (5 fake tools: sequential vs `gather` vs `TaskGroup`, with a timeline; a bounded fetcher with `Semaphore(5)`).
- **Build:** `runtime/scheduler/executor.py` (`ConcurrentExecutor`: outcomes ok/error/timeout/cancelled).
- **Done when:** the timeline shows overlap; results come back in index order, whatever order they finish in.

#### ☐ M2.5 Eager dispatcher (mechanism A)
- **Build:** `runtime/scheduler/dispatcher.py`: on `ArgsClosed`, validate → check the eager policy (**read-only tools only** by default) → start the task; at stream end, start any remaining calls; return results by index.
- **Concepts:** policies and defaults (why default-deny), validation as the commit point.
- **Done when:** a read-only tool starts before the stream ends; a side-effecting tool never does unless `eager_side_effects=True`.

#### ☐ M2.6 Argument provenance
- **Build:** `runtime/scheduler/provenance.py`: for each argument, record where its value came from (a tool-result JSON path, the user message, or a literal) on the `execute_tool` span. This feeds speculation in Phase 4.
- **Concepts:** JSON path walking, recursion. **Toy:** find where a value appears inside a nested dict.

#### ☐ M2.7 The runtime loop
- **Build:** `loop/runtime_loop.py`, composing the parser, dispatcher and executor behind the flags `eager`, `concurrent` and `eager_side_effects`.
- **Done when:** with all flags off, it behaves exactly like the serial loop (same answers on replay).

#### ☐ M2.8 Framework baselines
- **Concepts:** **LangGraph** (`create_agent`, `ToolNode`, state, middleware); **OpenAI Agents SDK** (Runner, `OpenAIChatCompletionsModel`, `function_tool`); LLMCompiler (plan a DAG upfront). *Learn:* LangChain Academy "LangGraph Essentials"; Agents SDK docs "Running agents"; the LLMCompiler paper abstract.
- **Toy:** the same 2-tool agent in LangGraph and in the Agents SDK, against the fake model.
- **Build:** `bench/baselines/{langgraph_default,agents_sdk_default,llmcompiler}/`, plus the Agents SDK seam spike (`spikes/agents_sdk_seam.py`) and its ADR.

#### ☐ M2.9 Phase 2 experiments
- **Do:** `p2_*.yaml` arms `serial`, `lg_default`, `sdk_default`, `llmcompiler`, `+D`, `+A`, `+A+D` over the latency profiles; the comparison-mode waterfall; the Phase 2 "How to verify" checks; the mechanism post.

---

### PHASE 3: Cache-friendly prompts (C) + real workloads

#### ☐ M3.1 How LLM serving caches work (learning milestone)
- **Concepts:** KV cache, prefill vs decode (again, deeper), PagedAttention, automatic prefix caching (block hashes; one changed early token invalidates everything after it), tokenization, chat templates. *Learn:* vLLM "Automatic Prefix Caching"; the PagedAttention paper (Kwon et al., SOSP 2023) abstract + intro; Hugging Face "Chat templates" docs.
- **Toy:** tokenize two prompts that differ in one early character and find their longest common token prefix.

#### ☐ M3.2 Canonical layout
- **Build:** `runtime/context/canonical.py` (sorted keys, stable tool order) + `runtime/context/layout.py` (`ContextBuilder`: append-only history, volatile content at the end, strict mode).

#### ☐ M3.3 Prefix-stability checker + chat-template audit
- **Build:** `runtime/context/prefix_check.py` (turn N must extend turn N−1's tokens exactly); run it on recorded episodes per model template; record the findings in `docs/conformance.md`.

#### ☐ M3.4 Session ID + cached-token capture
- **Build:** a per-episode `specrt.session_id` header; record `cached_tokens` and the prefix-cache metric deltas on spans.

#### ☐ M3.5 τ²-bench workload
- **Concepts:** using an external benchmark, user simulators, **train/eval splits** (needed for Phase 4–5). *Learn:* the `sierra-research/tau2-bench` README.
- **Build:** `bench/workloads/tau2/`, with a committed train/eval split file.

#### ☐ M3.6 RAG workload
- **Concepts:** **Docker basics** (image, container, ports, volumes), Postgres, **pgvector**, embeddings, chunking, retrieval. *Learn:* Docker "Get started"; the pgvector README; sentence-transformers quickstart.
- **Toy:** `foundations` naive RAG over a few docs with a NumPy index (Week 9 spec in `phase0.md`), then the same with pgvector in Docker.
- **Build:** `bench/workloads/rag/` (loader, embedder, tools `search`, `fetch_doc`, `summarize_section`).

#### ☐ M3.7 Phase 3 experiments
- **Do:** `naive_layout` vs `C` across shopdesk, τ² and RAG; `analysis/ttft_by_turn.py`; Phase 3 checks; the mechanism post.

---

### PHASE 4: Speculation with an n-gram predictor + safety gate (B.1)

#### ☐ M4.1 Safety policy
- **Concepts:** MCP tool annotations (read-only, destructive, idempotent, open-world), default-deny, threat modeling. *Learn:* MCP spec "Tool annotations"; phases.md Phase 4 decisions.
- **Build:** `tools/policy.py` + the `speculation_policy.yaml` schema; `eligible(spec, policy) -> (bool, reason)`.

#### ☐ M4.2 Traces → training sequences
- **Build:** `speculator/traces.py` (tool-name sequences, `arg_sources`, result shapes from `spans.jsonl`; τ² **train split only**).

#### ☐ M4.3 N-gram predictor
- **Concepts:** probability, n-gram / Markov models, backoff. *Learn:* Jurafsky & Martin, *Speech and Language Processing*, Ch. 3 (N-gram models), free online.
- **Toy:** a bigram model that predicts the next word on 5 sentences.
- **Build:** `speculator/ngram.py` (fit, top-k predict, save/load).

#### ☐ M4.4 Argument mapping + normalization
- **Build:** `speculator/argmap.py` (derive concrete arguments from provenance rules; **if any argument can't be derived, don't speculate**), `speculator/normalize.py`.

#### ☐ M4.5 Speculative result cache
- **Build:** `speculator/cache.py` (`SpecResultCache`: `adopt(call) -> Hit | Miss`, `cancel_unadopted()`).

#### ☐ M4.6 Cost gate
- **Concepts:** expected value, break-even (speculate only when expected time saved > cost). *Learn:* phases.md Phase 4 decisions + Spork's break-even frame in §0.2-B.
- **Build:** `speculator/gate.py` (estimated lead time from history, concurrency cap, λ).

#### ☐ M4.7 Speculative executor + loop integration
- **Build:** `speculator/executor.py` (re-check eligibility, separate budget, `specrt.spec.*` span attributes) and the `speculate` flag in `runtime_loop.py`.

#### ☐ M4.8 Losslessness tests
- **Concepts:** property-based testing in depth, shadow execution. *Learn:* Hypothesis docs "What you can generate".
- **Build:** a canary tool; a Hypothesis test (no side-effecting tool ever runs speculatively; every adopted result equals a fresh real execution); a strict-replay CI test on ≥10 recorded episodes per workload.

#### ☐ M4.9 Phase 4 analysis + experiments
- **Concepts:** calibration (reliability diagrams, ECE). *Learn:* scikit-learn "Probability calibration" user guide.
- **Build/do:** `analysis/speculation.py` (hit rate, waste, time hidden, calibration plot), the speculative lane in the waterfall, the `p4_sweep.yaml` sweep, Phase 4 checks, the mechanism post.

---

### PHASE 5: Fine-tuned predictor (B.2) + early prefetch (B.3)

#### ☐ M5.1 Fine-tuning fundamentals (learning milestone)
- **Concepts:** what fine-tuning is, SFT, **LoRA** (low-rank adapters: why so few trainable parameters), tokenizers + chat formats for training, loss curves, overfitting, train/val/test hygiene. *Learn:* Hugging Face "LLM Course" chapters on fine-tuning; PEFT docs "LoRA"; TRL "SFTTrainer" docs; the LoRA paper (Hu et al., 2021) abstract + method.
- **Toy:** LoRA-fine-tune a tiny model (≤0.5B) on 200 toy examples on Kaggle; watch the loss go down and the model overfit.

#### ☐ M5.2 Predictor dataset
- **Build:** `speculator/dataset.py` → `data/predictor/{train,val}.jsonl` + a dataset card (train split only, deduplicated).

#### ☐ M5.3 Training job
- **Build:** `training/train_lora.py` (TRL SFT + LoRA, YAML config, checkpoint every N steps, resume flag). The H100 job script only if you use the H100.

#### ☐ M5.4 Offline evaluation + GATE
- **Build:** `analysis/predictor_offline.py` (top-1/top-3 accuracy, exact argument match, ECE, latency p50/p95, expected time hidden vs n-gram).
- **GATE:** decide whether to serve it online.

#### ☐ M5.5 Serving the predictor
- **Concepts:** vLLM multi-LoRA serving, shared vs separate predictor deployment, GPU contention.
- **Build:** `speculator/learned.py` (same `Predictor` protocol as `ngram.py`).

#### ☐ M5.6 Early prefetch (B.3) + optional self-probe
- **Build:** `speculator/early.py` (a hook on `NameSeen`); `speculator/selfprobe.py` (optional, first to cut).

#### ☐ M5.7 Phase 5 experiments
- **Do:** arms `spec_ngram`, `spec_lora_shared`, `spec_lora_separate`, `spec_early`, (`spec_selfprobe`), `spec_off`; contention analysis; Phase 5 checks; the post (honest even if it fails).

---

### PHASE 6: Adapters + PyPI

#### ☐ M6.1 The Runtime facade
- **Concepts:** API design, facade pattern, config objects. **Build:** `src/specrt/core.py` (`Runtime`, `RuntimeConfig`).

#### ☐ M6.2 OpenAI Agents SDK adapter
- **Concepts:** adapter pattern / anti-corruption layer; reading a framework's source code. **Build:** `adapters/openai_agents.py` (`SpecrtModel`, `specrt_tools`, `with_specrt`).

#### ☐ M6.3 LangGraph adapter
- **Build:** `adapters/langgraph.py` (`SpecrtChatModel`, `SpecrtToolMiddleware`, `with_specrt`), resolving phases.md's step-3 GATE.

#### ☐ M6.4 Equivalence tests + examples
- **Build:** `tests/equivalence/` (vanilla vs wrapped under replay give identical outputs and tool sequences); `examples/` (before/after in about 5 changed lines).

#### ☐ M6.5 Docs + release
- **Concepts:** semver 0.x, trusted publishing to PyPI, release workflows. *Learn:* Python Packaging guide "Publishing package distribution releases using GitHub Actions"; PyPI "Trusted Publishers".
- **Build:** `docs/quickstart.md`, `docs/safety-policy.md`, `docs/configuration.md`, `.github/workflows/release.yml` → release **0.1.0**.

#### ☐ M6.6 Phase 6 experiments
- **Do:** `sdk_default` vs `sdk+specrt`, `lg_default` vs `lg+specrt` on τ² eval; Phase 6 checks.

---

### PHASE 7: Multi-replica routing + load sweeps (no Kubernetes)

#### ☐ M7.1 Router GATE
- **Concepts:** load balancing, session affinity, consistent hashing, prefix-aware routing. *Learn:* phases.md §0.2-C + Phase 7 decisions; llm-d docs.
- **Do:** find a router that runs **without Kubernetes** (llm-d may require it; check the vLLM production-stack router and the SGLang gateway). Write an ADR. If none works standalone, ask yourself whether to write a minimal session-affinity router (phases.md says don't build one, so this is your call).

#### ☐ M7.2 Multiple replicas as processes
- **Build:** a script that launches N vLLM processes + the router and health-checks all of them (on one or more cloud GPUs).

#### ☐ M7.3 Load generator
- **Concepts:** closed-loop vs open-loop load, steady-state windows, concurrency. **Build:** `bench/loadgen.py`.

#### ☐ M7.4 Sweeps
- **Do:** `p7_grid.yaml` (routing × C on/off at concurrency 8 and 32), `p7_breakeven.yaml` (spec arms × tool latency × concurrency 1/8/32).

#### ☐ M7.5 Break-even analysis
- **Concepts:** bootstrap confidence intervals, log scales, heatmaps. *Learn:* any intro to the bootstrap (e.g. the scipy `stats.bootstrap` docs).
- **Build:** `analysis/breakeven.py` (speedup vs tool latency, one line per concurrency, shaded 95% CI), the heatmap, waste vs load, cache hit rate by routing policy.

---

### PHASE 8: Final campaign, report, launch

#### ☐ M8.1 Freeze + final runs
- **Do:** freeze `docs/versions.md`, tag `bench-final-v1`, run the final campaign with the resumable runner (optional frontier comparison with a budget guard).

#### ☐ M8.2 Figures from archives
- **Build:** `make figures` (every figure and table regenerates from archived files).

#### ☐ M8.3 The report
- **Concepts:** structuring a technical report, related work, honest limitations, LaTeX basics. *Learn:* the arXiv submission guidelines; Overleaf's "Learn LaTeX in 30 minutes".
- **Build:** `report/` (abstract from phases.md §0.8; results only from `make figures`).

#### ☐ M8.4 README + demo
- **Build:** the README (claim, architecture diagram, quickstart, metrics table, "what didn't work"); `analysis/animate.py` → the side-by-side waterfall video.

#### ☐ M8.5 Launch
- **Do:** the arXiv submission, the launch post, per-mechanism deep-dive posts.

---

## 6. What's simplified or cut (vs phases.md)

| Item in phases.md | This plan | When it comes back |
|---|---|---|
| Kubernetes (`deploy/k8s/`, kind in CI) | **Cut** | Never (your decision) |
| Prometheus + Grafana + Jaeger + Docker Compose observability stack (Phase 1) | **Deferred.** JSONL files + `analysis/` are the source of truth anyway (ADR 0002). | Optional, any time you want live dashboards |
| OTLP exporter / collector | Deferred | With the dashboards |
| Apptainer + H100 job scripts | Deferred | When you actually get H100 access (M1.17, M5.3 or M8.1) |
| Modal / RunPod deploy | Only if the M1.11 GATE picks a bigger model | M1.11 |
| Phase 5 self-probe arm | Optional (phases.md cuts it first anyway) | M5.6 if time allows |
| Docker | Learned in Phase 3 (pgvector) instead of Phase 1 | M3.6 |

---

## 7. Concept index (where each fundamental is learned)

| Concept | Milestone |
|---|---|
| Packaging, imports, uv, pyproject | M1.1 |
| Classes, dataclasses, enums, type hints | M1.2 |
| Pydantic, settings, validation | M1.3, M1.5 |
| Randomness, seeding, hashing | M1.4 |
| Functions as objects, custom exceptions, first async | M1.5 |
| Test-data design, evals, success checkers | M1.6 |
| Async generators, streaming chunk format | M1.7 |
| HTTP, SSE, OpenAI SDK, context managers | M1.8 |
| Agent loop, tool calling, error-as-observation | M1.9 |
| Tracing, OpenTelemetry, semantic conventions, threading locks | M1.10 |
| vLLM, prefill/decode, TTFT/TPOT, tool parsers, GPUs | M1.11, M3.1 |
| Prometheus metrics | M1.12 |
| CLI, YAML, signals, idempotency, resumable jobs | M1.13 |
| pandas, critical path, percentiles | M1.14 |
| matplotlib / Plotly | M1.15 |
| Record/replay, GitHub Actions CI | M1.16 |
| State machines, stacks, Hypothesis | M2.2, M4.8 |
| asyncio in depth (TaskGroup, cancellation, semaphores) | M2.4 |
| LangGraph, OpenAI Agents SDK, LLMCompiler | M2.8, M6.2–M6.3 |
| KV cache, prefix caching, tokenization, chat templates | M3.1–M3.3 |
| Docker, Postgres, pgvector, embeddings, RAG | M3.6 |
| N-grams, probability, calibration, expected value | M4.3, M4.6, M4.9 |
| Safety policy, MCP annotations | M4.1 |
| Fine-tuning, LoRA, TRL, datasets, multi-LoRA serving | M5.1–M5.5 |
| Adapter pattern, packaging releases, semver, PyPI | M6.1–M6.5 |
| Load testing, routing, consistent hashing, bootstrap CIs | M7.1–M7.5 |
| Experiment design, reproducibility, technical writing | M8.1–M8.5 |

---

## 8. Open decisions (the plan stops and asks you at each)

| Where | Decision |
|---|---|
| M1.11 | Dev model + minimum task-success rate (ADR 0007); whether to pay for a bigger GPU |
| M1.17 / M5.3 / M8.1 | H100 access: ask your admin the Q2 questions in phases.md (scheduler, max job length, Docker allowed, pip, Hugging Face downloads) |
| M2.1 | Whether mechanism A can help with your model + parser |
| M5.4 | Whether to serve the learned predictor online |
| M7.1 | Which router runs without Kubernetes |
| Every GATE in phases.md | Stop, record the result, decide |