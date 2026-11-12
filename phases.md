# Speculative Agent Runtime — Build Phases

> **Status:** living spec, v1. Written 12 Nov 2026 for a build window of Apr–Sep 2027.
> **Owner:** Manav Jain. **Implementer:** Manav and Claude Code.
> **Rule zero:** this file contains no measured results. Every number that is a *result of this project* appears as `⟨TBM⟩` (to be measured) until `analysis/` produces it from a file in `bench/results/`. Numbers attributed to other papers are their own published, self-reported figures.

---

## How to use this document

**For Claude Code (implementation)**
- Implement phases in order. Phase N+1 starts only after Phase N's "How to verify" checks pass and are recorded in `docs/phase-log.md` (date, git SHA, pass/fail per check, links to result files).
- Each numbered implementation step is one PR-sized unit of work. Create files at the exact paths given.
- When you make an architectural choice that this file does not cover, write an ADR in `docs/adr/NNNN-<slug>.md` with four parts: context, decision, alternatives, consequences.
- **[GATE]** marks a check whose result can change the plan. Stop, report the result, and wait for a decision before continuing.
- **[LEARN]** marks core logic Manav implements himself. Claude Code writes the interface, type stubs and tests, and gives hints only when asked. It does not write the implementation unless explicitly told to. Remove the tag to delegate the step.
- Never write a number into README, docs, posts or the report unless a script in `analysis/` produced it from committed or archived result files.
- Pin every dependency. Any version in §0.5 is a snapshot from Nov 2026. Re-resolve at Phase 1 step 1.1 and record the result in `docs/versions.md`.

**For Manav (study and interviews)**
- Each phase has an "Architectural decisions" section, listed as decision → why → why not the alternatives. This is the material interviewers probe.
- Each phase has a "Tools / frameworks / concepts" section with an "interview angle" for every item.
- §0 is the related-work section of the arXiv report in draft form.

---

## Open assumptions (defaults used until you answer)

| # | Question | Default assumed in this plan | What changes if the answer differs |
|---|---|---|---|
| Q1 | Answered (Nov 2026): the H100 is shared and available only for limited time. No local GPU/RAM headroom for even a tiny model — Kaggle is the primary dev environment, not a fallback. | All development, not just correctness checks, happens in Kaggle notebooks against a small model. The H100 is used opportunistically for main/final runs. | — |
| Q2 | Answered (Nov 2026): queue details unknown. Ask the admin: scheduler name, maximum job length, Docker allowed?, can I pip install?, can the node download from Hugging Face? | Treat the H100 as optional. No phase depends on it (see the Compute plan below). | Once details are known, fill in `deploy/h100/README.md`. |
| Q3 | What is the status of the record/replay companion library? | Not usable when Phase 1 starts. Phase 1 builds a minimal recorder behind the `specrt.replay` interface, and the companion library replaces it later. | If it is ready, Phase 1 uses it directly and skips step 1.9's internal recorder. |
| Q4 | Answered (Nov 2026): multiple GPUs are unlikely. | Multi-replica runs use several short-lived cloud GPU containers (Modal or RunPod) for a few hours, or several vLLM processes sharing one GPU. | — |
| Q5 | Package name? | `specrt` (import name), repo `speculative-agent-runtime`. | Rename only. |

### Compute plan (prices checked 12 Nov 2026; re-check before spending)

**Rule:** all arms of one comparison (an ablation or a sweep) run on the **same GPU type, model and vLLM version**. The project claims *relative* gains between arms. Absolute numbers are always labeled with the GPU they came from. In this file, "H100" means "the benchmark GPU for that comparison".

| Tier | Where | GPU and cost | Used for |
|---|---|---|---|
| Dev | [Kaggle notebooks](https://gpuperhour.com/blog/free-cloud-gpus-and-credits) (users report ~30 GPU h/week, 12 h sessions); Google Colab free (no published quota) | T4/P100 class, free | Correctness, conformance probes, recording replay cassettes. Small model (≤4B, fp16). Verify that vLLM supports the T4 on the pinned version. |
| Main experiments | [Modal Starter plan](https://www.costbench.com/software/ai-gpu-cloud/modal/free-plan/) ($30/month free compute, up to 10 concurrent GPUs; confirm at signup) and/or [RunPod](https://www.runpod.io/gpu-cloud/pricing) L4/A40 ($0.59/hr) | 24–48 GB GPUs | Phases 2–5 ablations and sweeps with a mid-size model (verify that the model fits) |
| Headline confirmation | College H100 when available; otherwise RunPod H100 PCIe (from $1.99/hr, community cloud) | H100 | Phase 8 final campaign |
| Multi-replica | Several Modal GPU containers or RunPod pods for a few hours | Same GPU type as the main experiments | Phase 7 routing and load sweeps |
| Apply for | [Modal academic grant](https://gpuperhour.com/blog/free-cloud-gpus-and-credits) (up to $10k, application-based; written for graduate students and labs, so acceptance for an undergraduate is uncertain); Azure for Students ($100, no card; GPU VM eligibility not stated, so don't count on it) | — | Extra headroom |

**Cash budget ($50):** reserve it for RunPod H100 hours in Phase 8 and the optional frontier-API comparison. Free tiers cover everything else.

**Infrastructure impact:** add `deploy/modal/` (a Modal app that starts vLLM and runs `bench/runner.py`) next to `deploy/h100/`. The resumable runner (step 1.8) works unchanged, because Kaggle, Colab, Modal and RunPod sessions can all end abruptly, just like the H100 queue.

**Kaggle as the primary dev environment — consequences for Phase 1:**
- Kaggle notebooks run as a single interactive process with a 12-hour wall clock and no persistent background services across sessions. `vllm serve` and the runner cannot live in two separate always-on terminals the way they could on a VM.
- **Pattern:** start vLLM as a background subprocess from inside the notebook cell (`subprocess.Popen`, logs redirected to a file), poll `/health` in a loop, then run the benchmark/runner code in the same notebook process. One notebook = one job, same shape as an H100 batch job.
- Add `deploy/kaggle/run_notebook.py` — a plain script (not just a `.ipynb`) containing exactly this start-vLLM → health-check → run-runner → stop-vLLM sequence, so it can be pasted into a Kaggle notebook cell or run locally unchanged. Treat it as the dev-environment sibling of `deploy/h100/job_bench.sh`.
- Kaggle sessions can be closed, idle out, or hit the 12-hour cap mid-run. This is the **same failure mode as the H100 queue**, so the resumable episode design (step 1.8) is written and verified against Kaggle first, not treated as H100-only hardening.
- Weekly GPU quota (~30 h, user-reported, not officially published) is a shared budget across *all* of Phases 1–5 dev work, not just Phase 1. Track hours spent per phase informally in `docs/phase-log.md` so you notice if one phase is burning the budget.
- Model/data persistence: Kaggle notebook filesystems are not guaranteed to persist between sessions in the same way as a VM disk. Write benchmark results to a Kaggle Dataset (versioned output) or download them at the end of each session rather than assuming they'll still be there next time.

---

## 0. Prior Art & Positioning

This section summarizes a research pass done on 12 Nov 2026. Sources are linked inline. Figures from other work are their own published, self-reported numbers.

### 0.1 Bottom line

None of the four mechanisms is novel on its own:
- **Streaming (eager) tool dispatch** already ships in several agent frameworks.
- **Speculative tool execution** appears in at least nine papers from 2025–2026. Between them they cover all three planned predictor tiers.
- **Cache-aware and session-affinity routing** ships in llm-d and SGLang.
- **Same-turn parallel tool execution** is the default in both target frameworks.

What remains defensible and unclaimed:
1. A drop-in, framework-agnostic Python layer over a **stock, unmodified vLLM endpoint**. Almost all prior systems modify the serving engine.
2. Production safety: speculation is gated by **MCP annotations plus a local trust policy**, defaulting to deny.
3. A losslessness invariant that is **verified in CI with record/replay**.
4. An **independent, controlled, public benchmark of when each mechanism pays off and when it stops paying off**. Published results conflict sharply (see 0.2-B), so this is a real gap.

### 0.2 Per mechanism: what exists and how the claim changes

#### A. Streaming tool dispatch

| Prior art | What it does |
|---|---|
| Mastra ([PR #24211](https://github.com/mastra-ai/mastra/pull/24211), [PR #25005](https://github.com/mastra-ai/mastra/pull/25005)) | `eagerToolExecution`: a tool starts once its arguments finish streaming. Default-on for `agent.stream()` with eligible local tools. Includes a concurrency coordinator and once-only result adoption. |
| Laravel AI ([PR #1209](https://github.com/laravel/ai/pull/1209)) | `#[ExecuteToolsEagerly]`. Tools that require approval are not run early. |
| [cloudthinker-ai/eager-tools](https://github.com/cloudthinker-ai/eager-tools) ([blog](https://www.cloudthinker.io/blogs/eager-tool-calling-50-percent-faster-agents)) | Python/LangChain. Treats a new `tool_call_id` appearing in the stream as the signal that the previous call is complete. |
| Claude Code (reverse-engineered, [unofficial source](https://claude-code-from-source.com/ch07-concurrency/)) | `StreamingToolExecutor` starts concurrency-safe tools mid-stream. Indicative only. |
| OpenAI Agents SDK, LangGraph | Both execute tools **after** the model response completes. Neither dispatches mid-stream ([Agents SDK running agents](https://openai.github.io/openai-agents-python/running_agents/), [ToolNode](https://reference.langchain.com/python/langgraph.prebuilt/tool_node)). |
| Pydantic ≥2.10 `experimental_allow_partial` ([docs](https://docs.pydantic.dev/latest/concepts/experimental/)) | Partial JSON validation backed by jiter. Experimental, and documented as accepting some invalid JSON. |

**vLLM streaming is parser-dependent.**
- The Hermes parser re-parses the text so far and emits only the newly added argument fragments ([docs](https://docs.vllm.ai/en/v0.21.0/api/vllm/tool_parsers/hermes_tool_parser/)). It has known bugs, for example [#65242](https://github.com/vllm-project/vllm/issues/65242), where keys that come after `arguments` leak into the stream.
- For hermes-style JSON bodies, the `qwen3_xml` parser sends the arguments **in one piece when the call closes** ([PR #67164](https://github.com/vllm-project/vllm/pull/67164)).
- [#31871](https://github.com/vllm-project/vllm/issues/31871): with Qwen3-VL and Qwen3.5 on v0.17.0, streaming returns raw text instead of `tool_calls`.

**Claim change:** drop all novelty claims for A. A becomes a robust, parser-agnostic Python dispatcher with three properties: strict validation before dispatch, read-only-by-default eager policy, and a **per-parser conformance suite**. Its benefit is measured separately. It can only help when more output follows a closed call.

#### B. Speculative tool execution

| Paper / system | How it predicts | Safety | Published result (theirs) |
|---|---|---|---|
| Speculative Actions, Ye et al. ([arXiv 2510.04371](https://arxiv.org/abs/2510.04371), [code](https://github.com/naimengye/speculative-action)) | Faster speculator model predicts the action, its arguments and the observation; breadth-k speculation | Safety envelopes: idempotent, reversible or sandboxed | "Up to 55%" next-action accuracy, "up to 20%" latency reduction |
| PASTE, Sui et al. ([arXiv 2603.18897](https://arxiv.org/html/2603.18897v1)) | Pattern tuples mined from traces plus symbolic data-flow argument mapping | Authoritative and speculative calls kept separate; speculation only on slack resources | Task completion time −48.5% on average |
| Spork, Bai et al. ([arXiv 2607.03333](https://arxiv.org/html/2607.03333), [code](https://github.com/baihuajun24/spork)) | The serving model itself, forked off the prefix cache after the first decode token, with a log-prob gate | Strict name+args match; falls back to serial execution | τ²-airline 1.09×–1.18× mean speedup at 0.5–5 s tool floor; <0.3% TPOT overhead |
| Nichols et al. ([arXiv 2512.15834](https://arxiv.org/abs/2512.15834)) | Small speculative model drafts tool calls | — | Throughput gains |
| SPAgent ([arXiv 2511.20048](https://arxiv.org/pdf/2511.20048)) | Algorithm–system co-design for search agents | — | Reports Speculative Actions *increasing* latency by up to 26% in its setting |
| AOSpec ([arXiv 2608.00881](https://arxiv.org/pdf/2608.00881)) | Action and observation co-speculation; optimizes expected time hidden rather than hit rate | Sandboxes; effects that cannot be isolated are ineligible | 11.8–32.5% end-to-end latency savings |
| Speculate with Memory ([arXiv 2607.12236](https://arxiv.org/pdf/2607.12236)), Aegis ([arXiv 2508.19504](https://arxiv.org/pdf/2508.19504)), Speculative Interaction Agents ([arXiv 2605.13360](https://arxiv.org/pdf/2605.13360)) | Transition tables and memory; subtask-transition statistics; speculation from partial user input | Side-effect-free operations only; sensitive tools held back | — |
| SpeQL (cited in 2026 related work) | — | — | Speculative Actions got "no exact speculation hits" on its SQL traces, with latency reduction below 0.4% |
| AsyncLM ([arXiv 2412.07017](https://arxiv.org/abs/2412.07017)) | Not speculation: asynchronous, interruptible function calling | — | 1.6×–5.4× lower end-to-end latency vs synchronous calling |

**Coverage of the planned tiers:**
- Tier 1 (n-gram from traces) is covered by PASTE, Aegis and Speculate with Memory.
- Tier 2 (small fine-tuned predictor) is covered by Speculative Actions and Nichols. A LoRA predictor of 0.5–1.5B parameters is an incremental variant.
- Tier 3 (prefetch once the name is decoded) is close to Spork, which goes further.
- Gating on read-only/idempotent tools is standard in all of them.

**Claim change:** do **not** claim "first speculative tool execution." The claim becomes:

> A production-safe speculative tool-execution runtime that is gated by MCP annotations plus local policy, framework-agnostic, and runs over stock vLLM. Its losslessness invariant is verified by record/replay. It comes with a controlled public study of break-even conditions.

Use Spork's break-even frame (speedup requires roughly α·t_overlap ≥ T_oh) as the analytic model and test it empirically. Compare against **PASTE-style and Speculative-Actions-style predictors**, not just against "no speculation." Add a simplified Spork-style self-probe as an optional baseline arm (Phase 5).

#### C. Cache-aware context layout and routing

- **vLLM Automatic Prefix Caching** indexes KV blocks by chain hash: parent hash + block token IDs + extra keys such as LoRA IDs or `cache_salt` ([metrics docs](https://docs.vllm.ai/en/stable/design/metrics/), [arXiv 2604.17249](https://arxiv.org/pdf/2604.17249)). An exact token-prefix match is required. A single volatile early token invalidates every block after it.
- **Metrics:** `vllm:prefix_cache_queries` and `vllm:prefix_cache_hits` are token counters, exposed with a `_total` suffix. `vllm:gpu_prefix_cache_hit_rate` is deprecated/removed in V1.
- **llm-d v1.0.0** (20 Oct 2026) offers session affinity via the `session_id` strategy (since v0.9), `prefix-cache-scorer`, `precise-prefix-cache-scorer`, and "agent-aware serving" ([v0.9 blog](http://llm-d.ai/blog/llm-d-v0.9-hardened-for-scale), [Red Hat](https://developers.redhat.com/articles/2026/06/11/intelligent-inference-scheduling-llm-d-red-hat-ai)).
- **SGLang Model Gateway** uses a `cache_aware` routing policy by default ([docs](https://docs.sglang.io/docs/advanced_features/sgl_model_gateway)).
- **Continuum** ([arXiv 2511.02230](https://arxiv.org/html/2511.02230v5)) pins KV cache with a TTL during tool calls. This happens server-side.
- **Helium** ([arXiv 2603.16104](https://arxiv.org/pdf/2603.16104)) shows that framework execution order changes prefix-cache hit rates.

**Claim change:** adopt llm-d (or another existing router) for routing. **Do not build a router.** This project owns four things:
1. Deterministic, append-only prompt layout and tool-schema serialization.
2. Placement of volatile content at the end of the prompt.
3. A prefix-stability checker.
4. Session-ID propagation, with per-turn cached-token measurement.

Position C as *measured client-side discipline, complementary to server-side KV retention*.

#### D. Parallel independent calls

- LLMCompiler ([paper](https://arxiv.org/pdf/2312.04511), [repo](https://github.com/SqueezeAILab/LLMCompiler)) plans a DAG of tool calls upfront. The reference repo appears to be in maintenance mode.
- Both target frameworks already run same-turn tool calls concurrently. The Agents SDK does this by default with `max_function_tool_concurrency`. LangGraph does it through ToolNode and the Send API.
- Spork reports that only 15–25% of tool calls in GAIA/SWE-bench can run in parallel with their predecessor. That caps D's upside.

**Claim change:** D is table stakes. Keep only:
- concurrent same-turn execution with timeouts, deterministic result ordering and a partial-failure policy;
- an argument-provenance tracker that feeds B;
- an LLMCompiler-style planner implemented in-repo as a **baseline**.

### 0.3 Server-side agent systems (complementary, not competing)

Continuum, Parrot, Autellix, KVFlow, Ayo, Teola, Halo, InferCept, Conveyor and Helium all require changes to the serving engine. This project is a client-side, drop-in layer. The report should state that it composes with these systems. Details on Ayo, Teola, Halo, Parrot and Autellix were not re-verified; read them before writing related work in Phase 8.

### 0.4 Where the original brief is outdated

| Brief says | Reality (Nov 2026) | Consequence |
|---|---|---|
| "Frameworks dispatch tools only after the stream ends" | True for LangGraph and the Agents SDK. False for Mastra, Laravel AI and eager-tools. | Say "the Python frameworks we target do X". Cite eager prior art. |
| "Independent tool calls run one after another" | Both target frameworks already run same-turn calls concurrently. | The plain serial loop is a strawman. **Framework-default arms are mandatory baselines** for every claim. |
| "Use session-affinity routing" (implied: build it) | llm-d v0.9+ ships `session_id` affinity. | Adopt it. Emit a session ID. |
| "Measure prefix-cache hit rate from vLLM Prometheus" | Correct. Use `prefix_cache_hits_total / prefix_cache_queries_total`. The old gauge is gone. | Use the counters, not the gauge. |
| "Speculation is the novel part" | At least nine prior works exist. | Use the reframed claim in 0.2-B and 0.8. |
| "Gate on MCP `readOnlyHint`" | Annotations are **untrusted hints** per spec: "clients MUST consider tool annotations to be untrusted unless they come from trusted servers" ([MCP blog](https://blog.modelcontextprotocol.io/posts/2026-03-16-tool-annotations/)). | Annotation **and** local allow-list, default deny (Phase 4). |

### 0.5 Version snapshot (12 Nov 2026; re-verify at pin time)

| Component | Version found | Confidence |
|---|---|---|
| vLLM | 0.32.0 (18 Oct 2026) | PyPI |
| SGLang | v0.5.22 (13 Oct 2026) | Secondary source; verify |
| llm-d | v1.0.0 (20 Oct 2026) | Official blog |
| LangGraph | 1.2.20 (5 Nov 2026) | GitHub releases |
| openai-agents | 0.24.0 (15 Oct 2026). Exposes MCP annotations on converted tools (#5356). | PyPI |
| Pydantic | ≥2.10 (partial validation) | Patch version not captured |
| OTel GenAI semconv | Development status; moved to `open-telemetry/semantic-conventions-genai`. Span `execute_tool {gen_ai.tool.name}`. | Official repo |
| MCP spec | 2026-07-28; no ToolAnnotations changes since 2025-03-26 | Secondary source; verify |
| τ-bench | `sierra-research/tau2-bench` (τ²/τ³; domains include airline, retail, telecom, banking_knowledge) | Official repo |
| langchain-core, opentelemetry-sdk, Prometheus, Grafana, kind, k3s, pgvector | **Not verified.** Resolve at pin time. | — |

### 0.6 Framework decision: OpenAI Agents SDK first, LangGraph second, both before launch

- **Agents SDK first because of implementation effort.**
  - A wrapper around `OpenAIChatCompletionsModel` (custom `base_url` pointing at vLLM) sees every streamed chunk through a single seam with stable semantics.
  - Function tools can be wrapped to adopt precomputed results.
  - v0.24 exposes MCP annotations.
  - Building the core against one clean seam first keeps the core API honest.
- **LangGraph second because of hiring visibility.**
  - It has the larger installed base: ~44.8k GitHub stars and ~44.8M PyPI downloads in the last month per pypistats.
  - It shows up more often in enterprise stacks.
  - It is needed anyway as a baseline from Phase 2.
- **Both adapters before the public launch.** "Framework-agnostic" is only demonstrable with two adapters.

### 0.7 Not yet verified (check in Phase 1 or when first used)

- vLLM TTFT/ITL/e2e histogram names on the deployed version.
- vLLM OTel tracing flags and attribute names.
- `--enable-prompt-tokens-details` (cached tokens reported in `usage`).
- The prefix-cache reset endpoint.
- The `/tokenize` endpoint's chat support.
- llm-d session-ID header name, and whether llm-d runs without Kubernetes.
- Whether the vLLM production-stack router can run standalone.
- The single-H100 model shortlist.
- Whether LangGraph still ships an LLMCompiler example.

### 0.8 Reframed project claim (use verbatim in README and the arXiv abstract draft)

> A drop-in, safety-gated latency runtime for open-weights agents on stock vLLM. It composes eager tool dispatch, annotation-and-policy-gated speculative tool execution, cache-stable context layout and concurrent tool execution, with framework adapters for the OpenAI Agents SDK and LangGraph. It contributes an independent, reproducible benchmark of when each mechanism pays off and when it does not, with a losslessness invariant verified by record/replay.

---

## Phase plan overview

The schedule assumes ~20 h/week across Apr–Sep 2027, about 26 weeks. Week counts are estimates.

| Phase | Mechanism | Weeks | Exit artifact | Post |
|---|---|---|---|---|
| 1 | Baseline loop, instrumentation, waterfall | 4 | Baseline waterfall and opportunity table | #1: problem post with measured baseline |
| 2 | A (eager dispatch) and D (concurrent calls), plus framework baselines | 3 | Conformance matrix, A/D ablation | Mechanism post |
| 3 | C (cache-stable layout), τ² and RAG workloads | 3 | TTFT-vs-turn chart, hit rate | Mechanism post |
| 4 | B.1 heuristic speculation and safety | 4 | Hit/waste/latency vs tool latency | Mechanism post |
| 5 | B.2 LoRA predictor, B.3 early prefetch, self-probe arm | 4 | Predictor comparison and contention study | Honest failure post (likely) |
| 6 | Agents SDK and LangGraph adapters, PyPI | 3 | `pip install specrt`, equivalence tests | — |
| 7 | Multi-replica routing and load sweeps | 3 | Break-even curves and heatmaps | — |
| 8 | Final campaign, arXiv report, launch | 2 | Report, README table, video | Launch post |

**Cut order if behind schedule** (cut the first item first):
1. Phase 5 self-probe arm.
2. Phase 5 online LoRA serving (keep offline evaluation only).
3. Phase 7 Kubernetes manifests (keep process-level replicas).
4. The RAG workload (keep τ² and synthetic).

**Optional pre-work in the Dec 2026–Mar 2027 breaks:** Phase 1 steps 1.1–1.3 (pins, vLLM bring-up, the streaming conformance probe). This de-risks the H100 workflow early.

---

## Phase 1: Baseline agent loop, full instrumentation, latency waterfall

### What this phase builds

At the end of this phase the following exist:
- A plain, serial, OpenAI-compatible agent loop running against vLLM, with a synthetic customer-support tool domain whose mock tools have controllable latency.
- Telemetry that records every phase of every turn as OpenTelemetry spans, plus a raw per-chunk stream log.
- A resumable benchmark runner that survives H100 job kills.
- A latency waterfall chart and an **opportunity table** that quantify, from baseline data alone, how much time each of mechanisms A–D could recover.

Every later phase is measured with this exact instrumentation and chart. Phase 1 defines the measurement contract for the whole project.

### Architectural decisions

1. **Write a framework-free baseline loop first. Add framework baselines in Phase 2.**
   - *Why:* full control over timing boundaries; no hidden retries, callbacks or tracing; the span design is not shaped by one framework's abstractions.
   - *Why not start with LangGraph or the Agents SDK:* their internal steps, such as middleware, Send fan-out and tracing processors, would be timed inside a black box. You need a clean reference first.
   - *Caveat:* the plain serial loop is a weak baseline (§0.4). It is the reference for decomposition. Claims are made against framework defaults.

2. **Measure on the client and the server, and keep each in its place.**
   - *Why:* the client sees what the user experiences (TTFT, end-to-end time). The server (vLLM metrics, optional vLLM OTel spans) separates queueing from prefill and reports cached tokens.
   - *Why not client-only:* TTFT on its own mixes queueing, prefill and network.
   - *Why not server-only:* the server never sees tool time.

3. **Record raw stream chunks with timestamps (`chunks.jsonl`). Derive "arguments closed" times offline.**
   - *Why:*
     - The baseline must run unmodified, with no parsing overhead in its hot path.
     - The chunk log lets you replay "what if we had dispatched at chunk k" counterfactuals.
     - The same log answers the Phase 2 [GATE] about how each vLLM parser streams.
   - *Why not online detection in the baseline:* it would add the very mechanism you are trying to measure the absence of.

4. **Analysis reads JSONL span files. Jaeger/Grafana are for interactive viewing only.**
   - *Why:* H100 jobs may have no collector and no network. The files are versionable and reproducible, and the arXiv figures must regenerate from files.
   - *Why not query Jaeger or Tempo:* it ties results to a running service and loses data when the job dies.
   - *Implementation:* dual export. A custom JSONL `SpanExporter` is always on. OTLP export to a collector is optional.

5. **Use the OTel GenAI semantic conventions where they exist, and a `specrt.*` namespace for everything else.**
   - *Why:* standard names (`gen_ai.tool.name`, `gen_ai.usage.input_tokens`) make traces readable in any OTel GenAI tool and signal fluency.
   - *Why not all custom names:* that would give up interoperability for nothing.
   - *Risk:* the semconv has Development status. Pin a version in `specrt/telemetry/semconv.py` and treat it as an internal mapping.

6. **Use mock tools with injected, seeded latency distributions as the default workload.**
   - *Why:* tool latency is the main independent variable in every sweep. Real APIs add noise you cannot control, and they cost money.
   - *Why not real APIs:* not reproducible, rate-limited, and not free.
   - Realism comes from τ² and the RAG workload in Phase 3, plus heavy-tailed distributions. One example from the research: BrowseComp tool median 1.19 s vs P95 70 s.

7. **Make the episode the unit of resumability, with append-only JSONL.**
   - *Why:* H100 jobs get killed. An episode (one task × one arm × one repeat) is short and independent.
   - *Why not checkpoint mid-episode:* agent state plus in-flight LLM requests are not cleanly serializable, and re-running one episode is cheap.
   - *Why not a database (SQLite/Postgres):* JSONL on a shared filesystem has no service dependency. SQLite on network filesystems has locking issues.

8. **Use greedy decoding (temperature 0) with a fixed seed, plus repeats.**
   - *Why:* it reduces variance in tool sequences.
   - *Caveat:* vLLM is not bitwise-deterministic under batching, so run r ≥ 3 repeats per (task, arm) and report variance. Exact transcript equality is tested only under replay (Phase 4).

9. **Use matplotlib for publication charts and Plotly HTML for exploration.**
   - *Why:* matplotlib output is deterministic and vector-ready for arXiv, LinkedIn images and the README.
   - *Why not Grafana panels as figures:* not reproducible from files, and poor typography.
   - *Why not only Plotly:* static export is fiddly. Interactive charts stay a secondary output.

### Tools / frameworks / concepts used

**Python 3.12 + asyncio**
- *What:* Python's built-in event loop for concurrent I/O-bound tasks, such as waiting on an HTTP stream and sleeping mock tools.
- *Why here:* the agent loop is pure I/O orchestration. Later phases need to run many awaits at once: the stream, dispatch and speculation.
- *Alternatives:*
  - Threads: GIL issues and harder cancellation.
  - Trio/anyio: cleaner structured concurrency, but both frameworks and the OpenAI SDK are asyncio-native.
- *Interview angle:* "Agent latency is a scheduling problem over I/O waits, so the runtime is an asyncio scheduler. I use explicit cancellation and timeouts because speculative tasks have to be killable."

**uv (packaging and lockfile)**
- *What:* a fast Python package and project manager with a lockfile.
- *Why:* reproducible environments on the laptop, in CI and on the H100. Fast installs inside job scripts.
- *Alternatives:* Poetry (slower), pip-tools (more manual).
- *Interview angle:* "Lockfile-pinned environments are part of benchmark reproducibility, not hygiene."

**vLLM (OpenAI-compatible server)**
- *What:* a high-throughput LLM serving engine (PagedAttention, continuous batching, automatic prefix caching) with an OpenAI-compatible HTTP API and tool-call parsers (`--enable-auto-tool-choice --tool-call-parser <name>`).
- *Why:* open weights on one H100, real prefix-cache metrics, and standard client code.
- *Alternatives:*
  - SGLang: strong prefix caching via RadixAttention, but the brief's measurement plan targets vLLM metrics. Possible second backend later.
  - TGI, llama.cpp: weaker tool parsing and metrics.
- *Interview angle:* explain prefill vs decode, continuous batching, and why TTFT grows with uncached context. "I treat the server as a black box I measure, not one I modify. That's the drop-in constraint."

**Model selection (open-weights instruct model with tool calling)**
- *What:* a candidate shortlist that is **not verified** yet:
  - Main: Qwen3-32B in FP8, a Qwen3.5 MoE, or gpt-oss-20b.
  - Dev and predictor: a Qwen3 0.6B/1.7B/4B-class model.
- *Why it matters:* the parser and model pair decides whether arguments stream incrementally.
- *Selection criterion:* three checks in order. (1) Passes the synthetic suite at an acceptable success rate. (2) Streams tool calls correctly with a supported parser. (3) Fits one H100 with room for the KV cache.
- *Interview angle:* "I picked the model for parser conformance and KV headroom, not leaderboard rank."

**OpenTelemetry (traces, spans, attributes, events, exporters)**
- *What:* a vendor-neutral standard for telemetry.
  - A **trace** is a tree of **spans**.
  - A span has a start and end time (in nanoseconds), a parent, **attributes** (key/value pairs) and **events** (timestamped points inside the span).
  - **Exporters** send spans to files or backends.
- *Why:* it is a standard, gives nested timing, and allows explicit start/end timestamps, so spans can be reconstructed from chunk logs.
- *Alternatives:*
  - Langfuse/Phoenix: LLM-specific observability and nice UIs, but they add a service dependency and are less general.
  - Ad-hoc logging: not interoperable.
- *Interview angle:* walk through the span tree (below). Explain why you dual-export, and why semconv names matter.

**Prometheus + Grafana**
- *What:* Prometheus scrapes and stores time-series metrics such as vLLM's `/metrics` counters and histograms. Grafana visualizes them.
- *Why:* vLLM natively exposes `vllm:prefix_cache_*`, token counters and latency histograms. Grafana shows live load behavior in Phase 7.
- *Alternatives:* reading `/metrics` ad hoc (done anyway for per-episode deltas), Datadog (paid).
- *Interview angle:* "Counters vs gauges. Hit rate is `rate(hits)/rate(queries)` over a window, and per-episode deltas are only valid at concurrency 1."

**Jaeger (trace viewer, local dev only)**
- *What:* a UI for browsing traces.
- *Why:* fast debugging of span trees.
- *Alternatives:* Grafana Tempo (heavier to run locally).
- *Interview angle:* minor. "Viewer only; source of truth is files."

**Docker Compose (local observability stack)**
- *What:* declarative multi-container local setup: OTel collector, Jaeger, Prometheus, Grafana, and later Postgres.
- *Why:* one command to bring the stack up. Not used on the H100 if Docker is unavailable (Q2).
- *Alternatives:* manual installs.

**Apptainer / bare venv (H100 jobs)**
- *What:* Apptainer is the HPC container runtime that runs without root.
- *Why:* college clusters rarely allow Docker.
- *Interview angle:* "I designed the benchmark harness around a preemptible shared GPU: idempotent episodes, deadline-aware shutdown."

**Pydantic v2 (tool schemas)**
- *What:* defines tool argument models. Generates JSON Schema for the `tools=` parameter and validates arguments.
- *Why:* one source of truth for schema and validation. Used again for strict validation in Phase 2.
- *Alternatives:* raw JSON Schema plus `jsonschema` (two sources of truth).

**Latency concepts: TTFT, TPOT/ITL, E2E, p50/p95/p99, critical path**
- *What:*
  - TTFT: request sent → first token.
  - TPOT/ITL: time per output token.
  - E2E: task start → final answer.
  - p95: 95% of episodes are faster than this.
  - **Critical path:** the chain of activities that determines E2E. Only time on the critical path can be saved.
- *Interview angle:* "I attribute E2E to categories along the critical path. That's why overlap-based mechanisms (A, B) show up as tool time disappearing from the critical path, not as faster tools."

**pytest + GitHub Actions**
- *What:* the test runner and CI.
- *Why:* unit tests plus replay-based integration tests run on every push without a GPU.
- *Interview angle:* "CI never calls a model. It replays recorded traffic."

### Implementation steps

#### 1.1 Repository scaffold and pins (Week 1)

```
speculative-agent-runtime/
├── pyproject.toml              # uv-managed; extras: [bench], [dev], later [openai-agents], [langgraph]
├── uv.lock
├── README.md                   # claim (§0.8), quickstart, metrics table with ⟨TBM⟩
├── phases.md                   # this file
├── docs/
│   ├── adr/0001-baseline-loop-framework-free.md
│   ├── adr/0002-jsonl-as-telemetry-source-of-truth.md
│   ├── versions.md             # pinned versions + date verified
│   ├── phase-log.md            # verification results per phase
│   └── prior-art.md            # expanded §0, grows into related work
├── src/specrt/
│   ├── __init__.py
│   ├── config.py               # pydantic-settings: endpoints, model, parser, paths
│   ├── types.py                # ToolCall, ToolResult, TurnRecord, EpisodeRecord (dataclasses)
│   ├── llm/
│   │   ├── client.py           # AsyncOpenAI streaming wrapper; timestamps every chunk
│   │   └── chunklog.py         # append chunk events to chunks.jsonl
│   ├── loop/
│   │   └── serial.py           # baseline serial agent loop
│   ├── tools/
│   │   ├── registry.py         # ToolSpec(name, args_model, fn, annotations, latency_profile)
│   │   ├── latency.py          # LatencyProfile: const | lognormal(p50,p95) | empirical; seeded
│   │   └── domains/shopdesk/   # synthetic domain
│   │       ├── data.py         # seeded fixture generator (customers, orders, shipments, kb)
│   │       ├── tools.py        # tool implementations against in-memory state
│   │       └── tasks.py        # task generator + deterministic success checkers
│   ├── telemetry/
│   │   ├── semconv.py          # attribute-name constants (gen_ai.* pinned + specrt.*)
│   │   ├── tracing.py          # tracer provider setup, dual exporters, span helpers
│   │   ├── jsonl_exporter.py   # SpanExporter -> spans.jsonl
│   │   └── vllm_metrics.py     # scrape/parse /metrics; per-episode counter deltas
│   ├── replay/
│   │   ├── interface.py        # Recorder/Player protocol (companion lib will implement)
│   │   └── minimal.py          # minimal cassette recorder (until companion lib is ready)
│   └── runtime/                # empty packages, created now so imports are stable
│       ├── __init__.py
│       ├── parser/  scheduler/  speculator/  context/
├── bench/
│   ├── runner.py               # resumable episode runner
│   ├── configs/
│   │   ├── p1_baseline_smoke.yaml
│   │   └── p1_baseline_main.yaml
│   └── results/                # gitignored; archived per run (see 1.8)
├── analysis/
│   ├── load.py                 # read spans/chunks/episodes into pandas
│   ├── derive.py               # derived timings: args_closed, critical path, opportunities
│   ├── style.py                # single fixed palette + category order for all charts
│   ├── waterfall.py            # per-episode and comparison waterfalls
│   ├── aggregate.py            # per-arm critical-path composition chart
│   └── opportunity.py          # opportunity table (A/B/C/D upper bounds)
├── deploy/
│   ├── compose/                # docker-compose: otel-collector, jaeger, prometheus, grafana
│   │   ├── docker-compose.yml
│   │   ├── otel-collector.yaml
│   │   ├── prometheus.yml
│   │   └── grafana/dashboards/vllm.json
│   └── h100/
│       ├── job_bench.sh        # start vLLM -> health -> warmup -> runner --deadline -> stop
│       ├── vllm_serve.sh       # model, parser, flags (single place)
│       └── README.md           # queue-specific notes (fill after Q2)
├── tests/
│   ├── unit/
│   ├── replay/cassettes/
│   ├── conformance/            # vLLM streaming probes (used by Phase 2 gate)
│   └── conftest.py
└── .github/workflows/ci.yml    # ruff, mypy (src only), pytest unit + replay; no GPU
```

- Resolve and pin current versions of vllm, openai, pydantic, opentelemetry-sdk/exporter-otlp, pandas, matplotlib, plotly and pytest. Record them in `docs/versions.md` with the date.
- Write ADR 0001 and ADR 0002 from decisions 1 and 4.

#### 1.2 vLLM bring-up and model smoke test (Week 1) [GATE-lite]

- `deploy/h100/vllm_serve.sh` must:
  - set model, `--enable-auto-tool-choice`, `--tool-call-parser`, `--max-model-len` and `--gpu-memory-utilization`;
  - leave prefix caching on (the default; verify);
  - enable cached-token reporting in usage if the flag exists (`--enable-prompt-tokens-details`; verify).
- Optionally enable vLLM OTel export (`--otlp-traces-endpoint`; verify the flag and attribute names on the pinned version).
- `tests/conformance/probe_stream.py` sends five fixed prompts that force one, two and three tool calls, and calls with trailing text. It saves raw chunks.
- Run the probe against 1–2 candidate models and parsers. Record in `docs/phase-log.md` whether arguments arrive **incrementally**, **atomically per call** or **only at the end of the message**. This is early input to the Phase 2 gate.
- Choose the main model and dev model. Write the choice in an ADR.

#### 1.3 Streaming client with chunk timing (Week 1)

`specrt/llm/client.py`:
- Use `AsyncOpenAI(base_url=...)` with `chat.completions.create(stream=True, stream_options={"include_usage": True})`.
- For every chunk, record `t_ns = time.perf_counter_ns()` relative to the episode's monotonic origin, together with the raw delta: content, `tool_calls[i].index`, `.id`, `.function.name`, `.function.arguments`, and `finish_reason`.
- Return an assembled response (text plus complete tool calls) and the chunk list.
- Capture `usage` from the final chunk: prompt tokens, completion tokens, and cached tokens if present.
- Clock rule: use **one monotonic clock** (`perf_counter_ns`) for all spans and chunks in an episode. Store the wall-clock origin once per episode for correlation with Prometheus.

#### 1.4 Tool registry, latency model, synthetic domain (Week 2)

`tools/registry.py`:
```python
@dataclass(frozen=True)
class ToolSpec:
    name: str
    args_model: type[BaseModel]
    fn: Callable[..., Awaitable[Any]]
    annotations: ToolAnnotations  # read_only, destructive, idempotent, open_world (MCP semantics/defaults)
    latency: LatencyProfile
    # later phases add: speculation policy, normalizer, timeout
```

**`tools/latency.py`**
- `LatencyProfile.sample(rng)` supports `const(ms)`, `lognormal(p50_ms, p95_ms)` (μ and σ solved from the two quantiles), and `empirical(list_ms)`.
- The RNG is seeded by `hash(episode_key, call_index)`, so identical episodes get identical injected latency across arms. **This is the key fairness property.**
- A global `latency_scale` is used for sweeps.

**shopdesk domain**

| Tool | Annotations |
|---|---|
| `get_customer(email)` | read-only |
| `list_orders(customer_id)` | read-only |
| `get_order(order_id)` | read-only |
| `get_shipment(tracking_id)` | read-only |
| `search_kb(query)` | read-only; keyword search for now, pgvector in Phase 3 |
| `update_address(order_id, address)` | side-effecting, idempotent |
| `issue_refund(order_id, amount_cents)` | side-effecting, destructive |

**Tasks**
- About 60 templated requests from a seed, across ~6 templates that need 2–8 tool calls. Templates include multi-call messages, for example "status of all my open orders".
- Success checking must be deterministic:
  - expected final-state diff for side-effecting tasks;
  - required facts (IDs, amounts, statuses) present in the final answer for read tasks.
- Do not use an LLM judge.

#### 1.5 Baseline serial loop (Week 2)

`loop/serial.py`:
1. Build the messages (system prompt, tool schemas via `tools=`, history).
2. Stream an LLM call and wait for the **stream end**.
3. Run each tool call **sequentially** in index order.
4. Append the assistant message and tool results in index order.
5. Repeat until there are no tool calls or `max_turns` (default 15) is reached.

Constraints:
- **No eager dispatch, no concurrency, no layout tricks.**
- Timestamps go into the system prompt only if the config flag `realistic_volatile_header` is on (default off in Phase 1; used as a Phase 3 arm).

#### 1.6 Telemetry: span design (Week 3)

**Trace = one episode.** Every span carries the resource attributes `service.name=specrt` and `specrt.run_id`, plus the episode-level attributes copied onto the root.

| Span name | Kind | Parent | Start → End | Required attributes |
|---|---|---|---|---|
| `agent.episode` | INTERNAL | — | Runner starts task → final answer returned | `specrt.episode_key`, `specrt.arm`, `specrt.workload`, `specrt.task_id`, `specrt.repeat`, `specrt.seed`, `specrt.git_sha`, `gen_ai.request.model`, `specrt.tool_call_parser`, `specrt.latency_profile`, `specrt.latency_scale`, `specrt.concurrency_level`; at end: `specrt.success` (bool), `specrt.n_turns`, `specrt.n_tool_calls`, `specrt.e2e_s` |
| `agent.turn` | INTERNAL | episode | Context build starts → last tool result appended (or final answer) | `specrt.turn_index`, `specrt.n_tool_calls`, `specrt.is_final` |
| `agent.context_build` | INTERNAL | turn | Message assembly and serialization | `specrt.n_messages`, `specrt.prompt_chars`, `specrt.prefix_hash` (sha256 of the serialized stable prefix; used in Phase 3) |
| `chat {model}` | CLIENT | turn | Request sent → stream closed | `gen_ai.operation.name=chat`, `gen_ai.request.model`, `gen_ai.request.temperature`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.response.finish_reasons`, `specrt.llm.cached_tokens` (if reported), `specrt.llm.ttft_s`, `specrt.llm.decode_s`, `specrt.llm.tpot_s`, `specrt.llm.n_chunks` |
| `llm.ttft` | INTERNAL | chat | Request sent → first content or tool-call chunk | (child span, timestamps only) |
| `llm.decode` | INTERNAL | chat | First chunk → last chunk | (child span, timestamps only) |
| `execute_tool {tool}` | INTERNAL | turn | Tool function invoked → returned or raised | `gen_ai.tool.name`, `gen_ai.tool.call.id`, `gen_ai.tool.type=function`, `specrt.tool.call_index`, `specrt.tool.read_only`, `specrt.tool.side_effecting`, `specrt.tool.injected_latency_s`, `specrt.tool.outcome` (`ok`/`error`/`timeout`/`cancelled`), `specrt.tool.dispatch` (Phase 1 always `post_stream`; later `eager`, `speculative`), `specrt.tool.speculative` (bool; false in Phase 1), `specrt.tool.args_bytes` |
| `agent.append` | INTERNAL | turn | Tool results appended to history | `specrt.n_results` |

**Span events on `chat {model}`.** These can be computed offline and written as derived records (see 1.7). Online emission is optional.
- `specrt.first_token`
- `specrt.tool_call.name_seen {index, name}`: first chunk in which the tool name is complete.
- `specrt.tool_call.args_closed {index}`: first chunk at which the accumulated arguments parse as complete JSON.

**Reserved for later phases (define now so the schema is stable):**
- Speculation span `speculate {tool}` with attributes `specrt.spec.predictor`, `specrt.spec.p`, `specrt.spec.outcome` (`hit_inflight`/`hit_done`/`miss`/`cancelled`/`stale`) and `specrt.spec.wasted_s`.
- Predictor span `predict`.
- Attribute `specrt.session_id` (Phase 3).

**Optional server-side detail.** If vLLM OTel tracing is enabled and propagates `traceparent`, vLLM's own request span nests under `chat {model}` and splits queue time from prefill. Verify attribute names before relying on them.

**Exporters (`telemetry/tracing.py`):**
- `JsonlSpanExporter`: always on. Writes one line per span with name, trace/span/parent IDs, start/end in ns relative to the episode origin, attributes and events. Uses `SimpleSpanProcessor` so a killed job loses at most the in-flight span.
- `OTLPSpanExporter`: optional (env flag). Sends to the compose collector, which forwards to Jaeger.

**vLLM metrics (`telemetry/vllm_metrics.py`):**
- Scrape `/metrics` before and after every episode. Store deltas of:
  - `vllm:prompt_tokens_total`
  - `vllm:generation_tokens_total`
  - `vllm:prefix_cache_queries_total`
  - `vllm:prefix_cache_hits_total`
  - `vllm:num_preemptions_total`
- Verify exact names against the deployed version and record them in `docs/versions.md`.
- Mark deltas `valid_for_episode = (concurrency == 1)`.

#### 1.7 Derivations and opportunity analysis (Week 4)

`analysis/derive.py` works from `spans.jsonl` and `chunks.jsonl`.

- **`args_closed[i]`:** accumulate argument fragments per tool-call index across chunks. It is the first chunk index where `json.loads` on the accumulated string succeeds. This is an O(n²) offline pass, which is fine.
- **`name_seen[i]`:** the first chunk with a non-empty name for index i.
- **Critical-path attribution:** sweep the episode timeline. At each instant, assign time to exactly one category:
  1. `llm_ttft` if a TTFT interval is active;
  2. else `llm_decode` if decode is active;
  3. else `tool` if any tool span is active;
  4. else `client_overhead`.

  Overlapped time therefore counts once, under the LLM category. Under speculation, hidden tool time disappears from `tool` automatically.
- **GPU-idle fraction:** the share of E2E with no `chat` span active.

`analysis/opportunity.py` produces a per-episode and an aggregated table. Every value is `⟨TBM⟩` until measured.

| Opportunity | Definition (upper bound, from baseline only) |
|---|---|
| A: eager dispatch | Σ over turns of (decode_end − args_closed[i]) for calls that could start earlier, capped by tool duration |
| D: concurrency | Σ over turns with ≥2 calls of (Σ tool_i − max tool_i) |
| C: cache | Uncached prompt tokens per turn that were present in the previous turn's prompt. Reported as tokens and as the TTFT gap vs turn 1. |
| B: speculation | Critical-path tool time of read-only tools from turn 2 onward (the most speculation could hide) |
| Overhead | Client overhead on the critical path |

This table decides **which mechanism to build first and what each is worth**. It is also the content of LinkedIn post #1.

#### 1.8 Resumable runner and H100 job (Week 3)

`bench/runner.py --config X.yaml [--deadline-s N] [--max-episodes N]`:
- The config expands to a list of episodes. `episode_key = sha256(canonical_json(arm_config) + task_id + repeat + git_sha_of_src)`.
- **Run directory layout:** `bench/results/<run_id>/` contains `config.yaml`, `episodes.jsonl` (summary; **the line written last** marks completion), `spans.jsonl`, `chunks.jsonl`, `vllm_metrics.jsonl` and `env.json` (versions, GPU, driver).
- **Resume:**
  - Read completed keys from `episodes.jsonl` and skip them.
  - Spans and chunks from incomplete episodes (no summary line) are ignored by `analysis/load.py`, which filters to completed keys.
- **Durability:** flush and `os.fsync` after each summary line.
- **Deadline:** before starting an episode, check `remaining_time > p95_episode_time × 1.5`. Otherwise exit with code 3 ("requeue").
- **SIGTERM:** set a stop flag. The current episode either finishes within the grace period or is abandoned (no summary line, so it is not counted).
- **Warmup:** N warmup episodes per job, tagged `specrt.warmup=true` and excluded from analysis.
- **Prefix-cache control:** reset the cache between arms if the endpoint exists (verify). Otherwise restart vLLM between arms and record the restart.

`deploy/h100/job_bench.sh`:
1. Start vLLM in the background.
2. Poll `/health`.
3. Run the runner with `--deadline-s` equal to the job wall time minus a margin.
4. Stop vLLM.
5. Requeue itself on exit code 3, if the scheduler allows.

Archive each finished run as a tarball with its checksum, and record it in `docs/phase-log.md`. Results are not committed to git.

#### 1.9 Minimal replay (Week 3)

- `replay/interface.py`: a `Recorder` protocol (`record_llm(request, chunks)`, `record_tool(name, args, result)`) and a `Player` protocol (strict matching on the canonical request body).
- `replay/minimal.py`: a cassette file per episode.
- CI integration test: replay one recorded baseline episode and assert the same final answer and the same span tree shape. Timing is not compared.

#### 1.10 Latency waterfall chart: exact specification (Week 4)

**Per-episode waterfall (`analysis/waterfall.py --episode <key>`):**
- **X-axis:** "time since episode start (s)", linear, starting at 0. In comparison mode, all panels share the same x-max.
- **Vertical guides:** a dashed line at each `agent.turn` start, labeled `T1…Tn` at the top.
- **Y-axis: fixed lanes, top to bottom.** A lane is drawn even when empty, so charts from all phases align.
  1. **LLM:** per turn, one bar for TTFT (`llm.ttft`) followed by one bar for decode (`llm.decode`). If server spans exist, TTFT is split into queue and prefill.
     - **Hatched overlay** on the decode bar from the earliest `args_closed` to decode end, labeled "A-recoverable".
     - A small tick at each `name_seen` and `args_closed`.
  2. **Tools:** one sub-row per concurrent slot (row count = max observed concurrency; 1 in Phase 1). One bar per `execute_tool`, labeled with the tool name.
     - Read-only tools have a solid fill. Side-effecting tools have the same fill with a thick outline.
     - Within a multi-call turn, calls after the first are hatched as "D-recoverable".
  3. **Speculative:** empty in Phase 1. Later, hits have a filled outline, misses are grey, and cancelled ones are cut off.
  4. **Client:** `agent.context_build` and `agent.append` bars.
  5. **GPU idle:** a thin strip shaded wherever no `chat` span is active.
- **Per-turn annotation** under each LLM bar: `in ⟨tok⟩ · cached ⟨tok⟩ · out ⟨tok⟩`. This makes the cache-miss waste visible.
- **Colors:**
  - One fixed palette in `analysis/style.py` with one color per **category**: ttft, decode, tool, speculative, overhead, idle.
  - **Never color by arm.** Arms are separated by panel.
  - The palette must be colorblind-safe.
- **Summary box (right margin):** E2E, Σ TTFT, Σ decode, critical-path tool time, overhead, GPU-idle %, success ✓/✗. Every value comes from `derive.py`.
- **Title:** `task <id> · arm <name> · model <m> · parser <p> · latency <profile×scale>`.
- **Outputs:** `figures/waterfall_<key>.svg` and `.png` (300 dpi), plus `waterfall_<key>.html` (Plotly, with hover showing span attributes).

**Comparison mode (`--compare arm1,arm2,...` for the same task, repeat and seed):** panels stacked vertically with a shared x-axis. This is the before/after image for each mechanism post.

**Aggregate ablation chart (`analysis/aggregate.py`):**
- One horizontal stacked bar per arm.
- Segments are median critical-path seconds per category: ttft, decode, tool, overhead.
- Overlay a p95 E2E marker and the success rate as a text label.
- Arm order is fixed: `serial → framework-default → +A → +A+D → +C → +B.1 → +B.2 → all`.
- This chart, with the opportunity table, is the core results figure of the arXiv report.

**Why this design:**
- Fixed lanes and categories make every phase's chart directly comparable.
- Critical-path attribution makes overlap gains visible without double counting.
- The hatched "recoverable" overlays connect each kind of waste to the mechanism that targets it.

#### 1.11 Week-by-week (≈20 h/week)

| Week | Weekend focus | Weekday focus | Done when |
|---|---|---|---|
| 1 | 1.1 scaffold, pins; 1.2 vLLM up on H100 | 1.3 streaming client; conformance probe | Probe chunk logs saved for ≥1 model/parser; model ADR written |
| 2 | 1.4 registry, latency model, shopdesk data and tasks | 1.5 serial loop; success checkers | Smoke config runs end-to-end locally with the dev model |
| 3 | 1.6 spans, exporters, metrics scraping | 1.8 runner and job script; 1.9 replay; CI | A killed job resumes with no duplicates (verified) |
| 4 | 1.10 waterfall and aggregate charts; 1.7 opportunities | Main baseline run on H100; phase log; post #1 draft | All checks below pass |

### How to verify this phase worked

1. **Span completeness.** For every completed episode:
   - exactly one `agent.episode`;
   - `n_turns` × `agent.turn`;
   - one `chat` per turn;
   - one `execute_tool` per tool call.
   - No orphan spans (every parent ID resolves).

   Automated: `pytest tests/unit/test_span_tree.py` on a recorded run.
2. **Timing consistency.**
   - Children lie within their parent's interval (tolerance 1 ms).
   - In the serial loop, tool spans do not overlap each other or the `chat` span of the same turn.
   - Critical-path categories sum to E2E within 1%.
3. **Latency injection fairness.** The same `episode_key` minus arm yields an identical injected latency sequence across two arms (unit test on `LatencyProfile` seeding).
4. **Resumability.**
   - Start a 30-episode run and kill it with SIGKILL mid-episode, twice. After resume: exactly 30 summary lines, no duplicate keys, and analysis loads 30 episodes.
   - Also test SIGTERM with the deadline path (exit code 3).
5. **Metrics sanity.** At concurrency 1:
   - the episode's Σ `gen_ai.usage.input_tokens` equals the `vllm:prompt_tokens_total` delta (within warmup exclusions);
   - hits ≤ queries.
6. **Replay CI.** The GitHub Actions workflow passes with no GPU and no network to a model.
7. **Charts.**
   - The waterfall for one 4+ turn episode renders.
   - The hatched A/D overlays appear on multi-call turns.
   - The annotation tokens match the span attributes.
   - The aggregate chart renders with one arm (serial).
8. **Baseline dataset.** At least three latency profiles have been run on the H100 with r ≥ 3 repeats, the opportunity table is filled from data, and `docs/phase-log.md` has links. All reported numbers come from `analysis/`.

### Dependencies / blockers

- H100 access works: a model can be downloaded or is present on the shared filesystem, and a job can expose vLLM on localhost to the runner inside the same job (Q2).
- A model with a working vLLM tool parser is identified (step 1.2).
- The decision on the replay library (Q3) is needed only for step 1.9.

---

## Phase 2: Streaming tool dispatch (A) + concurrent independent calls (D) + framework baselines

### What this phase builds

- An incremental tool-call stream parser.
- An eager dispatcher that validates and starts tools mid-stream.
- A concurrent same-turn executor with timeouts and deterministic result ordering.
- An argument-provenance tracker (used by Phase 4).
- Three baseline arms with identical instrumentation:
  - LangGraph default agent;
  - OpenAI Agents SDK default agent;
  - an in-repo LLMCompiler-style planner.
- A per-parser streaming conformance matrix.
- A spike validating the Agents SDK adapter seam.

### Architectural decisions

1. **[GATE] Verify vLLM's streaming behavior before building A.**
   - Classify each candidate (model, parser) as incremental, atomic-per-call, end-of-message or broken.
   - *Decision rule:*
     - Incremental or atomic-per-call: proceed. Atomic-per-call still allows dispatching call 0 while call 1 decodes.
     - End-of-message: A has no benefit on that pair. Switch parser or model, or document A as inapplicable there.
   - *Why first:* this one check decides whether mechanism A has anything to gain.
2. **Write a hand-written incremental closure detector (stack + string/escape state) instead of re-parsing with partial JSON on every chunk.**
   - *Why:*
     - O(1) amortized work per character, whereas re-parsing the full buffer each chunk is O(n²).
     - It gives an explicit "closed" signal. Partial parsers return a best-effort value, not closure.
     - Learning value.
   - *Why not Pydantic `experimental_allow_partial` or jiter for dispatch:* experimental, documented as accepting some invalid JSON, and no closure signal. Use partial parsing at most for early argument *peeking* in Phase 5 (B.3), never to decide dispatch.
3. **Validate strictly after closure (no partial mode). Dispatch only on success.** Invalid arguments fall back to normal post-stream handling, so the model or framework sees the same error it would have seen anyway.
4. **Use fallback closure signals in priority order:**
   1. The detector reports closed.
   2. A new `tool_calls[].index` appears, which seals the previous call (the eager-tools approach).
   3. `finish_reason == "tool_calls"`.
5. **Default eager policy: read-only tools only. Side-effecting tools are eager only if `eager_side_effects=True`.**
   - *Why:* if the stream fails after a call closes and the caller retries the whole LLM call, an eagerly executed side effect could run twice. Laravel AI also holds back tools that need approval.
   - *Why not always eager:* the gain for the rare side-effecting call is not worth a duplicate-write risk.
6. **Append results in call-index order regardless of completion order.**
   - *Why:* deterministic context. It is required for prefix-cache stability (Phase 3) and replay matching (Phase 4).
7. **Isolate failures per call.**
   - Use per-call tasks with `asyncio.timeout`, a global semaphore and per-tool semaphores.
   - *Why not `asyncio.TaskGroup` with default semantics:* it cancels sibling tasks when one fails. One tool timing out must not kill the others.
8. **Same-turn calls are independent by construction**: the model emitted them without seeing each other's results. "Dependency analysis" therefore applies **across turns**: tracking which argument values came from which earlier results. That feeds speculation.
   - *Why not build an LLMCompiler-style DAG planner as the product:* it needs a planner prompt (added latency, and the model's behavior changes). It is a baseline here.
9. **Framework baselines are instrumented by wrapping, not by framework tracing.** Wrap the chat model and the tools so they emit the same `specrt` spans. *Why:* chart comparability. Framework-native tracing has different span boundaries.

### Tools / frameworks / concepts used

**Incremental parsing / state machines** [LEARN]
- *What:* a parser that consumes input chunk by chunk and keeps minimal state between chunks: a stack of open containers, an `in_string` flag and an `escape` flag.
- *Why:* closure detection the moment the final `}` arrives.
- *Alternatives:* full re-parse per chunk; jiter partial parsing.
- *Interview angle:* "It's the valid-parentheses problem plus a string-mode state machine. The stack catches mismatches that a depth counter misses. I separate 'syntactically closed' from 'semantically valid' — Pydantic is the second gate."

**Pydantic TypeAdapter / `model_validate_json` (lax mode)**
- *What:* fast JSON validation into typed models (Rust core).
- *Why:* schema correctness before any side effect.
- *Alternatives:*
  - Strict mode: rejects `"5"` for an int, which models sometimes produce, and the framework would accept it.
  - `jsonschema`: slower, and a second source of truth.
- *Interview angle:* "Validation is the commit point for dispatch."

**asyncio tasks, semaphores, timeouts, cancellation**
- *What:* primitives for bounded concurrency.
- *Why:* concurrent tools with backpressure, and killable work.
- *Alternatives:* TaskGroup (cancels all on first failure), thread pools.
- *Interview angle:* "Partial-failure semantics: per-call isolation plus deterministic ordering."

**LangGraph (`create_agent`, ToolNode, middleware)**
- *What:* a graph-based agent framework. ToolNode runs the tool calls of a completed AIMessage in parallel. Middleware such as `wrap_model_call`/`wrap_tool_call` hooks into model and tool calls.
- *Why here:* the "LangGraph default execution" baseline arm.
- *Interview angle:* "I compare against framework defaults because they already parallelize same-turn calls. The serial loop overstates gains."

**OpenAI Agents SDK (Runner, OpenAIChatCompletionsModel, `max_function_tool_concurrency`)**
- *What:* a lightweight agent framework.
  - Point it at vLLM with `OpenAIChatCompletionsModel(openai_client=AsyncOpenAI(base_url=...))`.
  - It runs same-turn tools concurrently by default.
- *Important:* disable or redirect the SDK's default trace export (`set_tracing_disabled(True)` or a custom processor), or it will try to send traces to OpenAI. Verify the API on the pinned version.
- *Interview angle:* "Model/ModelProvider is the seam where a runtime can observe the token stream."

**LLMCompiler (planner → task fetching unit → executor)**
- *What:* the LLM plans a DAG of calls upfront, and independent nodes run in parallel.
- *Why:* the canonical parallel-planning baseline.
- *Interview angle:* "Planning upfront trades a planner call for parallelism. It loses when tool sequences depend on observations, and per Spork, most calls do."

### Implementation steps

1. **[GATE] Conformance matrix.**
   - Extend `tests/conformance/` into `probe_matrix.py` over candidate (model, parser) pairs.
   - Output `docs/conformance.md`. Columns: name-streams-early (bool); args mode (incremental / atomic-per-call / end-of-message / broken); multi-call ordering; known bugs (link).
   - Also mine the Phase 1 chunk logs.
   - **Stop and report.**
2. **`runtime/parser/closure.py` [LEARN].**
   - API:
     ```python
     class ClosureDetector:
         def feed(self, s: str) -> bool  # True once a top-level object closes
         @property
         def error(self) -> str | None
     ```
     State: stack, `in_string`, `escape`, `started`. Mismatched brackets set `error`.
   - Tests (written by Claude Code): braces and escaped quotes inside strings, Unicode, splits at every byte position (property test with Hypothesis: split a valid JSON corpus at random positions; closure must fire exactly at the final char), mismatches, and an empty `{}`.
3. **`runtime/parser/stream.py`: `ToolCallStreamParser`.**
   - Holds a per-index `{id, name, buffer, detector}`.
   - Emits events: `NameSeen(index, name, t)`, `ArgsClosed(index, args_str, t)`, `StreamEnded(t)`.
   - Implements the fallback closure signals (decision 4).
4. **`runtime/scheduler/dispatcher.py`: `EagerDispatcher`.**
   - On `ArgsClosed`: validate with `ToolSpec.args_model`; check the eager policy; start the task; record `specrt.tool.dispatch=eager`.
   - At stream end: start any remaining calls (`post_stream`).
   - Return results ordered by index.
5. **`runtime/scheduler/executor.py`: `ConcurrentExecutor`.**
   - Global and per-tool semaphores; per-tool timeout from `ToolSpec.timeout_s`.
   - Outcomes: `ok`/`error`/`timeout`/`cancelled`.
   - Error results are serialized to the model as tool messages (configurable).
6. **`runtime/scheduler/provenance.py`: `ArgProvenance`.**
   - For each argument value of a call, record which prior source it matches exactly: a tool-result JSON path, the user message, or "literal".
   - Store this on the `execute_tool` span as `specrt.tool.arg_sources` (compact JSON).
7. **`loop/runtime_loop.py`:** a loop variant composing the parser, dispatcher and executor, with feature flags `eager`, `concurrent` and `eager_side_effects`.
8. **Baselines:**
   - `bench/baselines/langgraph_default/`: `create_agent` + `ChatOpenAI(base_url=vLLM)` with wrapped tools and a wrapped model emitting specrt spans.
   - `bench/baselines/agents_sdk_default/`: Runner + `OpenAIChatCompletionsModel`.
   - `bench/baselines/llmcompiler/`: a minimal planner prompt producing a JSON DAG, plus an executor. Cite the paper and keep it small.
9. **Agents SDK seam spike** (`spikes/agents_sdk_seam.py`, not shipped): wrap `OpenAIChatCompletionsModel.stream_response`, feed the chunks to the parser, and have a wrapped `function_tool` adopt precomputed results. Write an ADR on whether the seam works. It is the input to Phase 6.
10. **Bench configs** `p2_*.yaml`. Arms: `serial`, `lg_default`, `sdk_default`, `llmcompiler`, `+D`, `+A`, `+A+D`. Run on the shopdesk tasks over the latency profiles.

### How to verify this phase worked

- **Parser correctness:** the property tests pass across 10k random splits, with zero false closures and zero missed closures.
- **Dispatch timing:**
  - In `+A` runs, every eagerly dispatched call has `execute_tool.start ≥ args_closed` and `< chat.end` whenever more output followed.
  - Average `(chat.end − execute_tool.start)` over eager calls = `⟨TBM⟩`.
  - Compare it with the Phase 1 "A-recoverable" estimate. The realized gain should be ≤ the upper bound. Investigate if not.
- **Equivalence:**
  - Under replay, `+A+D` produces the same tool calls, the same results in the same order and the same final answer as `serial` for every recorded episode.
  - The appended message list is byte-identical (canonical JSON).
- **Side-effect policy:** a test asserts that side-effecting tools are never dispatched before stream end unless `eager_side_effects=True`.
- **Ablation chart:** the aggregate chart for all Phase 2 arms, with success rate unchanged within noise (`⟨TBM⟩`).

### Dependencies / blockers

- **Step 1 GATE result.** If no available (model, parser) pair streams arguments before the end of the message, A is reduced to documentation only and the plan shifts weight to C and B.
- Phase 1 instrumentation and runner complete.
- LangGraph and openai-agents pinned versions confirmed working against vLLM tool calling.

---

## Phase 3: Cache-aware context layout (C) + realistic workloads

### What this phase builds

- A context builder that produces an append-only, deterministically serialized prompt with volatile content at the end.
- A **prefix-stability checker** that finds the first token where turn N's prompt diverges from turn N−1's.
- Session-ID propagation.
- Per-turn cached-token measurement.
- Two realistic workloads: a τ²-bench adapter (airline and retail, text mode) and a pgvector-backed RAG research agent.

### Architectural decisions

1. **Build C on the client, adopt routing later.** The client controls the prompt bytes, and routing exists in llm-d (§0.2-C). *Why not a custom router:* duplicated, worse work, and it weakens the "drop-in over stock vLLM" story.
2. **Canonical serialization everywhere.**
   - Tool schemas, tool arguments echoed in history, and tool results all use `json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
   - The tool list is in a stable order (by registration).
   - *Why:* nondeterministic dict ordering, for example API responses or set iteration, silently changes tokens.
3. **Prompt segments are typed:** `STATIC` (system, tools) → `APPEND_ONLY` (history) → `VOLATILE` (time, scratch memory, retrieved docs that change per turn).
   - The builder **refuses** to mutate an earlier segment and raises in strict mode.
   - *Why not trust developers:* prefix breakage is silent. Only the checker or the metrics reveal it.
4. **Verify the prefix at the token level, not the string level.**
   - Chat templates can rewrite earlier turns. A suspected example is templates that strip earlier `<think>` reasoning, which changes earlier tokens.
   - Re-tokenizing generated text can differ from the generated token IDs.
   - Only a token-level comparison through vLLM's tokenizer catches these.
   - *Why not compare strings:* the template is applied server-side.
5. **Cached tokens are the primary metric. TTFT is secondary.** TTFT is affected by queueing and load. Cached tokens directly show whether the prefix was reused.
6. **The baseline arm for C must be realistic, not contrived.**
   - Use `realistic_volatile_header` (timestamp in the system prompt) **only if** a surveyed framework or common practice does it. Survey LangGraph and Agents SDK default prompt construction and document the result in an ADR.
   - If the frameworks already keep the prefix stable, report C's measured gain honestly, including if it is roughly zero, and reframe C as a linter and guardrail.
7. **τ² user simulator:** run the same model on the same vLLM server. Tag spans `specrt.role=user_sim` and exclude them from agent critical-path metrics.
   - *Why:* no API budget is spent.
   - *Caveat:* user-simulator requests contend for the GPU. Document this and keep it constant across arms.

### Tools / frameworks / concepts used

**Prefix caching / KV cache / block hashing**
- *What:* vLLM stores attention key/value tensors per 16-token block (the default, per secondary sources), keyed by a chain hash over earlier blocks. A request reuses the longest matching run of whole blocks.
- *Why it matters:* every turn resends the history, and a cache hit skips prefill for it.
- *Interview angle:* "One changed token at position k invalidates every block after k. That's why volatile content goes last and serialization is canonical."

**vLLM `/tokenize` (verify chat support) and `cache_salt`**
- *What:* server-side tokenization of the chat-templated prompt; a per-request salt that partitions the cache.
- *Why:* the checker needs the server's exact token view. The salt matters for multi-tenant isolation (mention in the security discussion).

**τ²-bench (sierra-research/tau2-bench)**
- *What:* simulated customer-service tasks with a policy, tools, a database and an LLM user simulator. Success is measured by final database state (pass^k).
- *Why:* realistic, policy-driven tool sequences with long system prompts. Good for caching studies, and Spork used τ²-airline, so there is a comparison point.
- *Alternatives:* BFCL (accuracy, not latency), GAIA (web-heavy and costly).
- *Interview angle:* "I report pass^k next to latency so speedups can't be bought with accuracy."

**pgvector + Postgres**
- *What:* vector similarity search inside Postgres.
- *Why:* the most common production RAG stack component, and a realistic retrieval latency distribution.
- *Alternatives:* FAISS (in-process, unrealistic latency), dedicated vector databases (extra service).
- *Interview angle:* "The retrieval tool's latency is real, not injected. It cross-checks the mock-tool results."

**Embedding model (small, CPU)**
- *What:* a sentence-embedding model for indexing and querying the RAG corpus.
- *Why CPU:* keeps the GPU dedicated to the LLM under test.

### Implementation steps

1. `runtime/context/canonical.py`: canonical JSON helpers and a tool-schema canonicalizer (sorted keys, stable tool order, stripped nondeterministic fields).
2. `runtime/context/layout.py`: a `ContextBuilder` with typed segments, an append-only history, a volatile tail and strict mode.
3. `runtime/context/prefix_check.py`: tokenize the full prompt for turns N−1 and N, compute the longest common prefix of token IDs, and expect it to cover all of turn N−1's prompt. On divergence, report `{turn, position, tokens_before, tokens_after, decoded_context}`. Run it as an optional per-turn check (`specrt.prefix.stable` attribute) and as an offline tool.
4. **Chat-template audit:** run the prefix checker over a recorded multi-turn episode for each candidate model template, and record the findings (for example, reasoning stripping) in `docs/conformance.md`. If the template breaks the prefix, document the workaround (template option, disabling thinking, or accepting the break) in an ADR.
5. **Session ID:** generate `specrt.session_id` per episode, send it as an HTTP header (name configurable; the llm-d header is verified in Phase 7) and record it on spans.
6. **Cached-token capture:** record `usage.prompt_tokens_details.cached_tokens` if available, plus `vllm:prefix_cache_*` deltas at concurrency 1.
7. **`bench/workloads/tau2/`:**
   - Adapter running τ² airline and retail tasks through the specrt loop and baseline arms, in text mode.
   - Fixed user-simulator model and seeds.
   - Split task IDs into `train` (for Phase 4/5 trace mining) and `eval`, and write the split to a committed file.
8. **`bench/workloads/rag/`:**
   - Docker/Apptainer Postgres + pgvector, a corpus loader (choose an openly licensed corpus and document the license), and an embedding script.
   - A research-agent task set with tools `search(query)`, `fetch_doc(id)` and `summarize_section(id)`.
9. **Arms:** `naive_layout` (justified per decision 6) vs `C`, each at the Phase 2 best configuration, over shopdesk, τ² and RAG.
10. **New chart:** `analysis/ttft_by_turn.py`. X = turn index. Y = median TTFT (left axis) and cached-token fraction (right axis). One line per arm.

### How to verify this phase worked

- The prefix checker reports **zero divergences** for arm `C` over all recorded episodes on the chosen model, or each remaining divergence is explained in an ADR (for example, a template limitation).
- At concurrency 1, the per-turn cached tokens for `C` equal approximately the previous turn's prompt length rounded down to whole blocks: within one block, or `⟨TBM⟩` tolerance.
- The `ttft_by_turn` chart is generated. Report `naive_layout` vs `C` as `⟨TBM⟩`.
- The τ² pass^k for the C arm is not lower than the Phase 2 configuration within noise.
- RAG workload: the retrieval latency distribution is recorded, with p50/p95 = `⟨TBM⟩`.

### Dependencies / blockers

- Phase 2's ordered result appending (needed for determinism).
- vLLM reports cached tokens or the metric counters (verified in Phase 1).
- τ²-bench is runnable offline with a local model as the user simulator.

---

## Phase 4: Heuristic speculation (B.1) with safety and cost gate

### What this phase builds

A speculation subsystem that predicts the next tool call or calls from trace patterns and runs eligible ones early. Its parts:
- a safety policy (annotations plus a local allow-list, default deny);
- argument derivation from data-flow provenance;
- a cost gate and a concurrency cap;
- a speculative result cache with match-and-adopt;
- staleness rules;
- waste accounting.

It also includes a CI-enforced losslessness test based on replay.

### Architectural decisions

1. **When speculation fires:** right after turn N's tool results are appended, in parallel with turn N+1's LLM request. This is the window in which the model reads (prefill) and writes (decode) its next call. The saving is approximately `min(T_tool, T_lead)`, where `T_lead` is the time until the real call is issued.
2. **Eligibility requires all of the following:**
   - local policy `speculable: true`;
   - the server identity is trusted;
   - the tool schema hash matches the pinned hash;
   - `readOnlyHint: true`, or a local override with a written justification.

   Unannotated tools are denied. *Why:* the MCP spec says annotations are untrusted hints, and a server can lie or change a schema. *Why not annotations alone:* untrusted. *Why not an allow-list alone:* it ignores useful signal and is harder to maintain.
3. **Defense in depth:** eligibility is checked again **at execution time** inside the speculative executor, not only when the prediction is made. A canary side-effecting tool fails the test suite if it is ever invoked speculatively.
4. **Arguments come from provenance rules mined from traces** (PASTE-style symbolic data-flow). For example: `get_order.order_id ← list_orders.result.orders[0].id`. *Why not predict raw argument strings:* IDs are not predictable statistically. They flow from earlier results.
5. **Matching uses canonical normalization only by default. Per-tool normalizers are opt-in.**
   - *Why:* over-normalization causes wrong adoption, for example case-insensitive matching on case-sensitive IDs. Wrong adoption is a correctness bug. A miss only costs time.
6. **Staleness:** each speculable tool declares `max_staleness_s`. A result older than that when the real call arrives is a miss (`stale`). *Why:* read-only does not mean time-invariant (inventory, prices).
7. **Cost gate:** speculate if `p · E[min(T_tool, T_lead)] > (1 − p) · (c_tool + λ · load)`, and `inflight < cap`.
   - `p` is a calibrated hit probability.
   - `c_tool` is the per-call cost (money or rate limit; high for `openWorldHint` tools).
   - `load` is the current concurrency.
   - λ is tuned.

   *Why not hit rate alone:* AOSpec argues for optimizing expected time hidden rather than hit rate.
8. **Speculative results enter the context only via adoption** of a matching real call. In-flight hits are awaited (`hit_inflight`). Unadopted entries are cancelled at turn end if they are still running, and counted as waste.
9. **Losslessness verified by strict replay:**
   - Record a spec-off run's LLM traffic.
   - Replay the LLM in **strict request-matching mode** while running spec-on with live deterministic tools.
   - Any context difference makes the LLM request bodies differ, and the cassette fails.
   - *Why:* it proves the model saw byte-identical context, independent of GPU nondeterminism.

### Tools / frameworks / concepts used

**Branch prediction (analogy) and speculative execution**
- *What:* guess a future operation, execute it early, commit on a match and discard on a miss.
- *Interview angle:* "The CPU analogy breaks at side effects. A CPU's speculative state is invisible until committed, but a tool call hits the world. Hence policy gating plus a canary test."

**N-gram / Markov model with backoff**
- *What:* `P(next tool | last k tools)` estimated from counts. When a context is unseen, back off to a shorter k.
- *Why:* cheap, interpretable, a strong baseline for policy-driven workflows (τ²).
- *Alternatives:* PASTE pattern tuples (richer context features); learned models (Phase 5).

**Calibration (reliability diagram, ECE)**
- *What:* whether predicted probabilities match observed hit frequencies.
- *Why:* the cost gate multiplies by `p`, so miscalibration distorts the gate.
- *Interview angle:* "A gate is only as good as its probabilities."

**MCP tool annotations**
- *What:* `readOnlyHint` (default false), `destructiveHint` (default true), `idempotentHint` (default false), `openWorldHint` (default true). These are hints. The spec says to treat them as untrusted unless the server is trusted.
- *Interview angle:* "Annotations are necessary, not sufficient. Trust is a local decision keyed to server identity and schema hash."

**Property-based testing (Hypothesis)**
- *What:* generate many random inputs that must satisfy invariants.
- *Why:* to prove "no speculative side effects" and "adoption implies equality" across random traces.

### Implementation steps

1. `tools/policy.py` + `speculation_policy.yaml` schema: `{server_id, tool, schema_sha256, speculable, justification, max_staleness_s, cost_per_call, normalizer}`. Implement `eligible(spec, policy) -> (bool, reason)`.
2. `speculator/traces.py`: build training sequences from `spans.jsonl` (tool name sequences, `arg_sources`, result shapes). τ² uses the train split only.
3. `speculator/ngram.py`: fit and predict top-k `(tool, p)` with backoff, and serialize the fitted model.
4. `speculator/argmap.py`: mine the provenance rules (most frequent source path per (tool, arg) given the previous-tool context) and apply them to current results to produce concrete arguments. If any argument cannot be derived, do not speculate.
5. `speculator/normalize.py`: canonical JSON plus schema defaults; per-tool opt-in normalizers.
6. `speculator/cache.py`: `SpecResultCache` keyed by `(tool, canonical_args)`. Entries hold `{task, started_at, finished_at, result}`. Methods: `adopt(call) -> Hit|Miss`, `cancel_unadopted()`.
7. `speculator/gate.py`:
   - The cost gate, with `T_lead` estimated from history: running median of TTFT plus time to `args_closed` for this turn position.
   - Concurrency cap.
   - λ configurable.
8. `speculator/executor.py`: the speculative executor, which re-checks eligibility, tags spans `speculate {tool}` with `specrt.tool.speculative=true`, and isolates speculative work from the main executor's semaphores (separate budget).
9. Integrate into `loop/runtime_loop.py` behind the `speculate` flag. Emit `specrt.spec.*` attributes on adoption and record waste.
10. Tests:
    - Canary tool.
    - Hypothesis test: across random traces with random predictions, no side-effecting tool runs speculatively, and every adopted result equals the result of a fresh real execution (shadow-execute in test mode).
    - Strict-replay losslessness test in CI on at least 10 recorded episodes per workload.
11. Analysis:
    - `analysis/speculation.py`: hit rate, hit_inflight vs hit_done, stale rate, wasted calls, wasted tool-seconds, time hidden, and a calibration plot.
    - Waterfall "Speculative" lane populated.
12. Sweep config `p4_sweep.yaml`: tool latency scale grid × {spec off, spec on} × λ ∈ small grid, on τ² eval and shopdesk.

### How to verify this phase worked

- **Safety:** the canary test and the Hypothesis property tests pass. Zero speculative executions of ineligible tools across all benchmark runs. Analysis asserts this from spans: count of `speculative=true` on non-eligible tools must be 0.
- **Losslessness:** the strict-replay CI test passes.
- **Accounting identity:** for every episode, speculative calls = hits + misses + stale + cancelled.
- **Results (all `⟨TBM⟩`):** hit rate by workload, critical-path tool time removed, wasted calls %, and the E2E change vs the Phase 3 configuration, across the latency sweep. The **break-even point** is where the spec-on speedup crosses 1.0, plotted against tool latency.
- **Success rate:** unchanged within noise vs spec-off.

### Dependencies / blockers

- Phase 2's `ArgProvenance` and ordered execution; Phase 3's τ² workload with a train/eval split.
- Enough trace volume from Phases 2–3 runs: a minimum episode count per workload, to be decided after inspecting the data.
- The replay library supports strict request matching (companion library or `replay/minimal.py`).

---

## Phase 5: Learned predictor (B.2), early-token prefetch (B.3), self-probe baseline

### What this phase builds

- A LoRA-fine-tuned small model that predicts the next tool call with arguments, evaluated offline first, then served online under two serving strategies.
- Early-token prefetch, which speculates as soon as a tool name streams.
- An optional simplified Spork-style self-probe arm.
- A **GPU-contention study** showing when speculation hurts under load.

### Architectural decisions

1. **Evaluate offline before going online. [GATE]** The learned predictor goes online only if it beats the n-gram predictor on the eval split in **expected time hidden**, which combines hit@1 and calibration. *Why:* online runs cost H100 time, and a predictor that loses offline will lose online.
2. **Input and output format:**
   - Input: a compressed context made of the task or user request, the last k (tool, arg-summary, result-summary) triples, truncated, and the tool list.
   - Output: strict JSON `{"tool": ..., "args": {...}}` or `{"tool": null}`.
   - *Why compressed:* predictor latency must be much smaller than `T_lead`.
3. **Arguments: the model may predict them, but provenance rules override when available.** *Why:* IDs come from data flow, and the model is better at choosing the tool than at copying IDs.
4. **Two serving strategies, both benchmarked:**
   - (a) vLLM multi-LoRA on the main server, if the main model family allows sharing a base. Otherwise a small model in the same server is not possible, and (b) is used.
   - (b) A separate small vLLM instance on the same GPU with a reserved memory fraction.

   *Why both:* this is exactly the contention question. Speculative predictor work competes with the main model's batch.
5. **B.3 trigger:** the `NameSeen` event from the Phase 2 parser. The predictor or provenance rules fill the arguments conditioned on the known name. *Hypothesis:* the gain is small, because the window from name to arguments closing is short unless the arguments are long. Measure it honestly.
6. **Self-probe baseline (optional, cut first):** a simplified Spork-like probe that sends a parallel request with the same prompt (prefix-cache hit), small `max_tokens` and a tool-call-forcing setting, and uses its output as the prediction. Label it "Spork-inspired, not a reproduction." If Spork's released code runs on the pinned vLLM, prefer citing a run of it.

### Tools / frameworks / concepts used

**LoRA (PEFT) + TRL SFTTrainer**
- *What:* LoRA trains low-rank adapter matrices on top of frozen weights. TRL provides supervised fine-tuning loops.
- *Why:* fits small-model fine-tuning into short, preemptible H100 jobs. Adapters are small and can be swapped.
- *Alternatives:*
  - Full fine-tuning: more memory, slower, no benefit at this scale.
  - A classifier head over tool names only: simpler, but cannot produce arguments. Keep it as an ablation if time allows.
- *Interview angle:* "I treated the predictor as a latency-budgeted component. Its accuracy only matters through expected time hidden minus cost."

**Checkpoint/resume for training**
- *What:* save checkpoints every N steps (`save_steps`, `resume_from_checkpoint`).
- *Why:* the H100 queue kills jobs.

**vLLM multi-LoRA serving**
- *What:* serve adapters on one base model, selected per request.
- *Why:* zero extra base-model memory.
- *Tradeoff:* the adapter's requests share the batch with the main model's.

**Train/eval split hygiene**
- *What:* split by task ID, never by episode, so near-duplicate trajectories don't leak.
- *Interview angle:* "Trace leakage would inflate predictor accuracy, and therefore speculation gains."

### Implementation steps

1. `speculator/dataset.py`: build the SFT dataset from train-split traces (shopdesk + τ² train + RAG), apply the format above, deduplicate, and write `data/predictor/{train,val}.jsonl` with a dataset card.
2. `training/train_lora.py`: TRL SFT with LoRA, a config YAML, checkpointing every N steps, and the resume flag. `deploy/h100/job_train.sh`.
3. `analysis/predictor_offline.py`:
   - top-1 and top-3 tool accuracy;
   - exact argument match after normalization;
   - ECE;
   - predictor latency p50/p95;
   - **expected time hidden** under the Phase 4 gate, vs n-gram. All `⟨TBM⟩`.
   - **[GATE]** Report and decide whether to go online.
4. `speculator/learned.py`: client for strategy (a) or (b). It honors the same `Predictor` protocol as `ngram.py`.
5. `speculator/early.py`: B.3 hook on `NameSeen`.
6. `speculator/selfprobe.py` (optional).
7. Arms: `spec_ngram`, `spec_lora_shared`, `spec_lora_separate`, `spec_early`, `spec_selfprobe` (optional), and `spec_off`. Run at concurrency 1 and at the Phase 7 load levels (start with 1 and 8 here).
8. Contention analysis: main-request TTFT/TPOT inflation with speculation on vs off at each load level, from `chat` spans and vLLM histograms.

### How to verify this phase worked

- Offline gate report is committed (`docs/phase-log.md`) with the decision.
- Training resumes correctly after a forced kill: loss curve continuous, global step continues.
- Online arms meet the Phase 4 safety and losslessness checks unchanged (same CI tests).
- Contention results (all `⟨TBM⟩`): TPOT inflation per arm and load; the load level at which `spec_*` E2E exceeds `spec_off`. If it happens, this is the "honest failure" post.

### Dependencies / blockers

- Phase 4 complete, with enough train-split traces.
- The main model family supports sharing a base for multi-LoRA. If not, only strategy (b) is available.
- H100 time for training jobs.

---

## Phase 6: Framework adapters (OpenAI Agents SDK, then LangGraph) + PyPI release

### What this phase builds

- A stable core API.
- An Agents SDK adapter and a LangGraph adapter, so existing agents get A/C/D/B with a few lines of change.
- An equivalence test suite (vanilla framework vs framework + specrt under replay).
- Documentation.
- PyPI releases with extras.

### Architectural decisions

1. **The core API is event-based and framework-neutral:**
   - `Runtime.observe_stream(chunks) -> events`
   - `Runtime.dispatch(...)`
   - `Runtime.adopt(call) -> result | None`
   - `Runtime.after_results(results)`, which triggers speculation.

   Adapters only translate. *Why:* adapters stay thin and testable, and "framework-agnostic" is real.
2. **Agents SDK: a wrapped `Model`** that sees the stream, plus **wrapped function tools** that call `adopt()` before executing. *Why:* the single seam confirmed by the Phase 2 spike.
3. **LangGraph: wrap the chat model as primary, use middleware for tools.**
   - A `BaseChatModel` wrapper delegating to `ChatOpenAI` streaming sees chunks for certain.
   - `wrap_tool_call` middleware (or `ToolNode(wrap_tool_call=...)`) adopts results.
   - **[GATE]** Verify whether `wrap_model_call` middleware can observe streamed chunks. If it can, prefer it as the more idiomatic option.
4. **MCP annotations from the Agents SDK** (exposed since v0.24, verify) feed into the policy as inputs. The local allow-list is still required.
5. **Extras:** `specrt[openai-agents]` and `specrt[langgraph]`. The core has no framework dependencies.
6. **Trusted publishing (OIDC) from GitHub Actions to PyPI.** *Why:* no long-lived tokens.

### Tools / frameworks / concepts used

**Adapter pattern / anti-corruption layer**
- *What:* translate between the framework model and the core model.
- *Interview angle:* "The core never imports a framework. That's how I kept the runtime drop-in."

**Python packaging (pyproject, extras, semver 0.x, trusted publishing)**
- *Interview angle:* "Extras isolate heavy optional dependencies. 0.x signals API instability honestly."

**Equivalence testing**
- *What:* same inputs, two implementations, identical observable outputs.
- *Why:* the drop-in promise is "same behavior, lower latency."

### Implementation steps

1. `src/specrt/core.py`: the `Runtime` facade and `RuntimeConfig` (feature flags A/C/D/B, policy path, predictor).
2. `src/specrt/adapters/openai_agents.py`: `SpecrtModel`, `specrt_tools(tools)`, and `with_specrt(agent, runtime)`. Disable or bridge Agents SDK tracing to OTel.
3. `src/specrt/adapters/langgraph.py`: `SpecrtChatModel`, `SpecrtToolMiddleware` and `with_specrt(...)` helpers. Resolve the step-3 GATE.
4. `examples/`: a minimal Agents SDK agent and a minimal LangGraph agent, each against vLLM, before and after (about 5 changed lines).
5. `tests/equivalence/`: for each adapter, run recorded tasks vanilla vs wrapped under replay. Assert identical final outputs and tool-call sequences.
6. Docs: `docs/quickstart.md`, `docs/safety-policy.md` (how to write `speculation_policy.yaml`, threat model) and `docs/configuration.md`.
7. Release workflow `.github/workflows/release.yml`: build, test, then publish on tag. Release `0.1.0`.
8. Bench arms: `sdk_default` vs `sdk+specrt`, and `lg_default` vs `lg+specrt`, on τ² eval.

### How to verify this phase worked

- `pip install specrt[openai-agents]` and `specrt[langgraph]` work in a fresh venv, and the examples run against vLLM.
- Equivalence tests pass in CI for both adapters.
- Framework arms are in the aggregate chart, with values `⟨TBM⟩`.
- The safety tests run through both adapters, not only the core loop.

### Dependencies / blockers

- Phase 2 Agents SDK spike ADR confirms the seam.
- The LangGraph streaming-observation GATE is resolved.
- Phases 2–4 are stable. Phase 5 is optional for the 0.1.0 release.

---

## Phase 7: Multi-replica routing + load sweeps

### What this phase builds

- A multi-replica serving setup using an existing router with session affinity and prefix-aware routing.
- A closed-loop load generator.
- The sweep grid across tool latency, context length and concurrency (1/8/32).
- Break-even curves and heatmaps.
- Kubernetes manifests as a deployable reference.

### Architectural decisions

1. **Adopt the router, don't build it.**
   - Candidates, in order:
     1. llm-d `session_id` affinity and prefix-cache scorers;
     2. the vLLM production-stack router, if it can run standalone with session or prefix-aware routing (verify);
     3. the SGLang Model Gateway, only if the backend is switched to SGLang.
   - The project's contribution is emitting a stable session ID and measuring the effect.
2. **Real sweeps run on N vLLM processes sharing one H100** (default, Q4). Each gets a fraction of `--gpu-memory-utilization` and a smaller model. Kubernetes (kind or k3s) is a reference deployment.
   - *Why:* one GPU, no root, preemptible jobs.
   - *Why not K8s on the H100:* likely impossible on a shared queue.
   - *Why not cloud GPUs:* the $50 budget does not cover sustained multi-GPU hours.
   - *Honest caveat:* replicas sharing one GPU contend for compute. State this clearly in the report.
3. **k3s over kind for any GPU Kubernetes.** k3s with the NVIDIA container toolkit and device plugin is a more direct single-node GPU path. kind needs extra tooling for GPU passthrough. Use kind only for CPU or small-model manifest validation in CI.
4. **Closed-loop load generation:** each of C concurrent sessions starts a new episode when its previous one finishes. *Why:* agent sessions are interactive, and open-loop arrivals would overstate queueing. Document the choice.
5. **Choose a subset of the grid.** The full factorial (arms × latency × context × concurrency × repeats) is computed first. If it exceeds the H100 budget, use a fractional design: full latency × concurrency for the key arms, and a reduced grid for the others.

### Tools / frameworks / concepts used

**llm-d (inference scheduler / EPP, Gateway API Inference Extension)**
- *What:* a Kubernetes-native control plane over vLLM with prefix-cache-aware and session-aware scoring. v1.0 adds "agent-aware serving".
- *Interview angle:* "I adopted the router and measured what client-side discipline adds on top. Those are separate concerns."

**Session affinity and consistent hashing**
- *What:* route by a session key so a conversation's KV cache stays on one replica. Consistent hashing limits remapping when replicas change.

**Kubernetes basics (Deployment, Service, GPU device plugin), k3s/kind**
- *Interview angle:* "I designed the manifests but ran sweeps on process-level replicas because of the hardware. Here's how the results would transfer."

**Load-test methodology**
- *What:* closed vs open loop, warmup, steady state, Little's law sanity checks.

### Implementation steps

1. **Router spike [GATE]:** pick the router that runs in the Q4 environment. Verify the session header name. Write an ADR.
2. `deploy/h100/multi_replica.sh`: launch N vLLM processes plus the router, and health-check all of them.
3. `deploy/k8s/`: manifests or Helm values for vLLM replicas plus llm-d (or the chosen router), and a Prometheus scrape config. CI validates manifests on kind with a tiny model or a mock server.
4. `bench/loadgen.py`: closed-loop sessions, arm config, steady-state window, per-session `session_id`.
5. Sweep configs:
   - `p7_grid.yaml`: routing ∈ {round_robin, session_affinity, prefix_aware} × C ∈ {off, on} at concurrency 8 and 32.
   - `p7_breakeven.yaml`: spec arms × tool latency grid × concurrency {1, 8, 32}.
6. Analysis:
   - `analysis/breakeven.py`: x = tool latency (log scale), y = E2E speedup vs `framework-default + A + D + C`, one line per concurrency, shaded 95% bootstrap CI.
   - Heatmap of speedup over (latency × concurrency).
   - Waste % vs load.
   - Prefix-cache hit rate by routing policy.

### How to verify this phase worked

- Routing check: with session affinity, all requests of a session land on the same replica (from router logs or replica IDs on spans), and the cache hit rate is higher than with round-robin. Values `⟨TBM⟩`.
- The load generator reaches steady state: throughput is stable within the window.
- Every grid point has ≥ r repeats and bootstrap CIs.
- Break-even plots regenerate from archived results with one command.

### Dependencies / blockers

- Q4 hardware answer.
- A router candidate that runs without cluster privileges, or GPU K8s access.
- Phases 3–5 complete for the arms being swept.

---

## Phase 8: Final benchmark campaign, arXiv tech report, launch

### What this phase builds

- A frozen-version final benchmark campaign, including an optional small frontier-API comparison.
- A reproducibility package.
- The arXiv tech report.
- A README metrics table, a demo video generated from real span data, and the launch posts.

### Architectural decisions

1. **Freeze everything before the final run:** model, parser, vLLM, frameworks, specrt git SHA and configs. Every figure states the frozen versions.
2. **Frontier-API comparison is optional and capped at the remaining budget.** Compute the projected spend first: tokens per episode (from Phase 1–7 data) × price × episodes, kept within the remainder of the $50.
   - *Purpose:* show that the client-side mechanisms A, B and D transfer to hosted APIs. Provider-managed caching makes C different there; say so.
3. **The demo video is rendered from real spans** (an animated waterfall replay of the same task, baseline vs full), not screen-recorded. *Why:* honest and reproducible.
4. **Report scope matches §0.8.** Include a "what didn't work" section, for example contention and B.3 if it underperforms.

### Tools / frameworks / concepts used

**arXiv submission**
- *What:* preprint server. First-time submitters to a category usually need an **endorsement**. Arrange one early, for example from a faculty member or a co-author with arXiv history.
- *Categories:* cs.DC primary, cs.LG/cs.AI cross-list (decide in an ADR).

**Reproducibility package**
- *What:* configs, pinned lockfile, result archives with checksums, a `make figures` command that regenerates every figure.

**Bootstrap confidence intervals**
- *What:* resample episodes to estimate uncertainty on medians and p95.
- *Interview angle:* "Every number in the report has a CI and a script that produced it."

### Implementation steps

1. `docs/versions.md` freeze; tag `bench-final-v1`.
2. Run the final campaign: configs from Phases 2–7 at the final arm set, executed with the resumable runner.
3. Optional frontier comparison under `bench/frontier/`, with a budget guard that aborts when projected spend exceeds the cap.
4. `make figures`: regenerate all figures and tables from archives.
5. `report/` (LaTeX): abstract (from §0.8), introduction, background, related work (from §0 and `docs/prior-art.md`), design (A–D, safety model, losslessness), implementation, methodology, results (all from `make figures`), break-even analysis, limitations and what didn't work, reproducibility.
6. README: claim, architecture diagram, quickstart, metrics table (filled only from `analysis/` output), "what didn't work", links.
7. `analysis/animate.py`: an animated side-by-side waterfall exported to MP4 for the demo video.
8. Posts: launch post (headline metric from the table, repo, report, video). Medium deep-dives per mechanism.

### How to verify this phase worked

- A fresh clone plus the archived results gives the same figures and tables from `make figures`.
- Every number in README and the report traces to a figure or table script (spot-check 10 numbers).
- The arXiv submission is accepted for listing.
- `pip install specrt` and the quickstart work on a clean machine.

### Dependencies / blockers

- arXiv endorsement secured (start in Phase 6).
- All prior phases complete or explicitly cut, with the cuts documented under "what didn't work" or "future work".
