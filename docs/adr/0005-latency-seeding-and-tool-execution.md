# 0005: Latency seeding and tool execution semantics

- **Status:** accepted
- **Date:** 2026-11-28
- **Phase:** 1 (step 1.4)

## Context

Tool latency is the main independent variable in every sweep. Phase 1 check 3 requires
that the same episode, apart from its arm, gets an identical injected latency sequence
in every arm. `phases.md` says to seed with `hash(episode_key, call_index)`. But step 1.8
defines `episode_key` as a hash that *includes* the arm config and the git SHA, and
Python's built-in `hash()` of a string is salted per process. Taken literally, the spec
would give every arm, every commit and every process different latencies.

Later phases also change *when* and *in what order* tools run: concurrently (D), eagerly
mid-stream (A), speculatively and cancellably (B). The executor's semantics must stay
fair and safe under all of them.

## Decision

1. **Latency key.** `latency_key = sha256(canonical_json(workload, task_id, repeat, seed))`.
   It excludes the arm and the git SHA.
2. **Per-call RNG.** Each call gets `random.Random(sha256(latency_key, call_ordinal)[:8])`.
   `call_ordinal` is the call's 0-based position among the episode's model-emitted calls.
   There is no shared RNG stream, so sampling order cannot change any value.
3. **Profiles.** `ConstLatency`, `LogNormalLatency` (μ = ln p50, σ = ln(p95/p50) / z₀.₉₅,
   optional cap ≥ p95) and `EmpiricalLatency`, as a union of frozen dataclasses with
   `sample(rng) -> ms` and `describe()`. `LatencyPlan` adds the global `scale` and
   per-tool `overrides`.
4. **Execution order.** The executor validates arguments first (no latency on failure),
   then sleeps for the injected latency, then runs the tool function, which never awaits.
   Domain failures raise `ToolError` and are returned to the model. Any other exception
   propagates and voids the episode.
5. **State.** Each episode calls `generate_shop(seed)` for its own fresh state.

## Alternatives

- *Seed from `episode_key` as written:* breaks check 3 across arms and across commits.
- *Built-in `hash()`:* differs between processes unless PYTHONHASHSEED is pinned
  everywhere, which is easy to forget on Kaggle or Modal.
- *One RNG per episode, drawn in call order:* concurrent or eager dispatch would consume
  draws in a different order, so arms would diverge.
- *Seed on (tool name, args) instead of ordinal:* robust to reordering, but a speculative
  call with mispredicted args would get a different latency than the real call. It also
  departs further from the spec. Revisit in Phase 4 if needed.
- *Sleep inside each tool function, or after the state change:* a cancelled speculative
  or timed-out call could leave a side effect behind, and per-tool sleeps duplicate code.
- *Deep-copy one template state:* works, but regeneration is cheap and cannot alias.

## Consequences

- All arms use common random numbers, which reduces variance in arm-versus-arm differences.
- A latency profile's draws stay stable across code changes. A deliberate change to the
  workload must change the seed or the task set, not rely on a new git SHA.
- If arms produce different call sequences, ordinal k may be a different tool in each
  arm. Each still gets the same uniform draw, pushed through that tool's profile.
- Cancelling a call during its latency is guaranteed to have no side effect (tested).
