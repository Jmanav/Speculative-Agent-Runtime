# 0001: Framework-free baseline agent loop

- **Status:** accepted
- **Date:** 2026-11-12
- **Phase:** 1

## Context

Every later mechanism (A–D) is measured as a change against a baseline. If that baseline runs inside a framework, the framework's internal steps (middleware, fan-out, tracing processors, hidden retries) are timed inside a black box, and the span design is shaped by its abstractions.

## Decision

Phase 1 uses a plain, serial, OpenAI-compatible agent loop (`src/specrt/loop/serial.py`) with no agent framework. Framework baselines (OpenAI Agents SDK, LangGraph) are added in Phase 2.

## Alternatives

- **Start with LangGraph or the Agents SDK:** rejected for Phase 1. Their internals would be timed opaquely, and we need a clean reference for decomposition first.

## Consequences

- Full control over timing boundaries; nothing runs that we did not write.
- The serial loop is a weak baseline (phases.md §0.4). It is the reference for decomposing latency. Headline claims are made against framework defaults, not against this loop.
