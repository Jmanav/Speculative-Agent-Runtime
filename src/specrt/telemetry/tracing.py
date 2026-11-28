"""Tracer provider setup, dual exporters, span helpers.

phases.md step 1.6; the clock and file contract is ADR 0006.

How an episode is traced
------------------------
1. `Telemetry.episode(info)` takes `origin_ns = perf_counter_ns()` and
   `wall_origin_ns = time_ns()` together and returns an `EpisodeTrace`.
2. While the episode runs, the loop *records* spans into the EpisodeTrace as plain
   in-memory objects (`PendingSpan`) with monotonic start/end times. No OTel call, no
   export and no file I/O happens on the timed path. Anything costly (scanning chunks
   for TTFT, building attribute dicts, hashing the prefix) is deferred with
   `EpisodeTrace.defer` / lazy attributes and runs in step 3.
3. `EpisodeTrace.finish(...)`, called by the runner after it has taken the episode's
   end time, materializes the whole tree as OTel spans with explicit times
   `wall_origin_ns + (t - origin_ns)` (never OTel's default clock), registers the trace
   in the `EpisodeIndex` so the JSONL exporter can find the episode key and origin,
   ends children before parents and the root last, then unregisters the trace.

Why buffer instead of live spans: with `SimpleSpanProcessor`, ending a live span writes
and flushes a line synchronously, which would put file I/O between tool calls and inside
the measured E2E. Buffering keeps telemetry off the critical path, as the chunk log
does. The cost is that a killed job loses the in-flight episode's spans, which analysis
ignores anyway because that episode has no summary line (step 1.8).

Concurrency (Phase 7): each EpisodeTrace is independent, holds its own parent links and
never touches the OTel "current span" context, so episodes may run concurrently. The
exporter resolves episodes by trace ID, not by global state.

Exporters: JSONL is always on, behind `SimpleSpanProcessor`. OTLP (gRPC) is optional and
uses `BatchSpanProcessor` so an unreachable collector can never block the runner.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter_ns, time_ns
from types import TracebackType
from typing import Any, Self

from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.completion_usage import CompletionUsage
from opentelemetry import trace as trace_api
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace import SpanKind, Status, StatusCode
from opentelemetry.util.types import AttributeValue

from specrt.config import SpecrtSettings
from specrt.llm.chunklog import ChunkRecord
from specrt.telemetry import semconv as sc
from specrt.telemetry.jsonl_exporter import EpisodeClock, EpisodeIndex, JsonlSpanExporter
from specrt.tools.registry import ToolAnnotations
from specrt.types import ToolCall, ToolDispatch, ToolOutcome, ToolResult

Attrs = dict[str, AttributeValue]
LazyAttrs = Callable[[], Mapping[str, AttributeValue]]

INSTRUMENTATION_NAME = "specrt"


@dataclass(frozen=True)
class EpisodeInfo:
    """The `agent.episode` start attributes (phases.md §1.6 table)."""

    episode_key: str
    arm: str
    workload: str
    task_id: str
    repeat: int
    seed: int
    git_sha: str
    model: str
    tool_call_parser: str
    latency_profile: str
    latency_scale: float
    concurrency_level: int
    warmup: bool = False
    session_id: str | None = None  # reserved, Phase 3

    def attributes(self) -> Attrs:
        attrs: Attrs = {
            sc.EPISODE_KEY: self.episode_key,
            sc.ARM: self.arm,
            sc.WORKLOAD: self.workload,
            sc.TASK_ID: self.task_id,
            sc.REPEAT: self.repeat,
            sc.SEED: self.seed,
            sc.GIT_SHA: self.git_sha,
            sc.GEN_AI_REQUEST_MODEL: self.model,
            sc.TOOL_CALL_PARSER: self.tool_call_parser,
            sc.LATENCY_PROFILE: self.latency_profile,
            sc.LATENCY_SCALE: float(self.latency_scale),
            sc.CONCURRENCY_LEVEL: self.concurrency_level,
            sc.WARMUP: self.warmup,
        }
        if self.session_id is not None:
            attrs[sc.SESSION_ID] = self.session_id
        return attrs


@dataclass(frozen=True)
class _Event:
    name: str
    t_ns: int  # monotonic
    attributes: Attrs


@dataclass(eq=False)
class PendingSpan:
    """A span recorded in memory with monotonic times; emitted by `EpisodeTrace.finish`."""

    name: str
    start_ns: int
    kind: SpanKind = SpanKind.INTERNAL
    end_ns: int | None = None
    attributes: Attrs = field(default_factory=dict)
    lazy_attributes: list[LazyAttrs] = field(default_factory=list)
    events: list[_Event] = field(default_factory=list)
    error: str | None = None  # None: status UNSET; otherwise status ERROR with this text
    children: list[PendingSpan] = field(default_factory=list)

    @property
    def ended(self) -> bool:
        return self.end_ns is not None

    def set_attribute(self, key: str, value: AttributeValue) -> None:
        self.attributes[key] = value

    def set_attributes(self, attributes: Mapping[str, AttributeValue]) -> None:
        self.attributes.update(attributes)

    def add_event(
        self, name: str, t_ns: int, attributes: Mapping[str, AttributeValue] | None = None
    ) -> None:
        self.events.append(_Event(name, t_ns, dict(attributes or {})))

    def fail(self, description: str) -> None:
        self.error = description

    def end(self, end_ns: int) -> None:
        if self.end_ns is not None:
            raise RuntimeError(f"span {self.name!r} already ended")
        if end_ns < self.start_ns:
            raise ValueError(f"span {self.name!r} would end before it starts")
        self.end_ns = end_ns


class EpisodeTrace:
    """One episode's span buffer and clock. Create it with `Telemetry.episode`."""

    def __init__(
        self,
        info: EpisodeInfo,
        *,
        origin_ns: int,
        wall_origin_ns: int,
        telemetry: Telemetry | None,
    ) -> None:
        self.info = info
        self.origin_ns = origin_ns
        self.wall_origin_ns = wall_origin_ns
        self._telemetry = telemetry
        self.root = PendingSpan(sc.SPAN_EPISODE, origin_ns, attributes=info.attributes())
        self.trace_id: int | None = None  # set when emitted
        self._finished = False
        self._deferred: list[Callable[[], None]] = []

    @property
    def episode_key(self) -> str:
        return self.info.episode_key

    @property
    def recording(self) -> bool:
        """False for the no-op path; callers may skip computing span attributes."""
        return self._telemetry is not None

    @property
    def finished(self) -> bool:
        return self._finished

    def to_unix_ns(self, t_ns: int) -> int:
        """ADR 0006 clock rule: monotonic ns -> epoch ns for OTel."""
        return self.wall_origin_ns + (t_ns - self.origin_ns)

    def span(
        self,
        name: str,
        start_ns: int,
        *,
        parent: PendingSpan | None = None,
        kind: SpanKind = SpanKind.INTERNAL,
        attributes: Mapping[str, AttributeValue] | None = None,
    ) -> PendingSpan:
        """Open a span (end it later with `.end(t_ns)`). `parent=None` means the root."""
        if self._finished:
            raise RuntimeError("episode trace already finished")
        span = PendingSpan(name, start_ns, kind, attributes=dict(attributes or {}))
        (parent or self.root).children.append(span)
        return span

    def add_span(
        self,
        name: str,
        start_ns: int,
        end_ns: int,
        *,
        parent: PendingSpan | None = None,
        kind: SpanKind = SpanKind.INTERNAL,
        attributes: Mapping[str, AttributeValue] | None = None,
        lazy_attributes: LazyAttrs | None = None,
        error: str | None = None,
    ) -> PendingSpan:
        """Record a finished span. `lazy_attributes` is evaluated at emission time,
        off the timed path; it must only read data that is no longer mutated."""
        span = self.span(name, start_ns, parent=parent, kind=kind, attributes=attributes)
        if lazy_attributes is not None:
            span.lazy_attributes.append(lazy_attributes)
        span.error = error
        span.end(end_ns)
        return span

    def defer(self, fill: Callable[[], None]) -> None:
        """Run `fill` when the episode finishes, before emission and off the timed path.
        It may set attributes and events and add child spans; it must only read data
        that is no longer mutated by then."""
        if self._finished:
            raise RuntimeError("episode trace already finished")
        self._deferred.append(fill)

    def _run_deferred(self) -> None:
        deferred, self._deferred = self._deferred, []
        for fill in deferred:
            fill()

    def finish(
        self,
        *,
        success: bool | None,
        n_turns: int,
        n_tool_calls: int,
        end_ns: int | None = None,
        e2e_s: float | None = None,
        error: str | None = None,
    ) -> float:
        """Set the end attributes, end the root at `end_ns` (default: now) and emit all
        spans. Returns `specrt.e2e_s`, which defaults to (end_ns - origin_ns) / 1e9.

        `success=None` (the episode errored before it could be checked) is written as
        `specrt.success=false`; pass `error` to also mark the root status ERROR.
        """
        if self._finished:
            raise RuntimeError("episode trace already finished")
        end = perf_counter_ns() if end_ns is None else end_ns
        self._run_deferred()
        e2e = (end - self.origin_ns) / 1e9 if e2e_s is None else e2e_s
        self.root.set_attributes(
            {
                sc.SUCCESS: bool(success),
                sc.N_TURNS: n_turns,
                sc.N_TOOL_CALLS: n_tool_calls,
                sc.E2E_S: e2e,
            }
        )
        if error is not None:
            self.root.fail(error)
        self.root.end(end)
        self._finished = True
        if self._telemetry is not None:
            self.trace_id = self._telemetry._emit(self)
        return e2e

    def abandon(self, error: str, end_ns: int | None = None) -> None:
        """Emit what was recorded, with root status ERROR, for an episode that did not
        reach `finish` (an exception, or a stop request). Unended spans are ended at the
        root's end time with status ERROR."""
        if self._finished:
            return
        end = perf_counter_ns() if end_ns is None else end_ns
        self._run_deferred()
        self.root.fail(error)
        self.root.end(max(end, self.origin_ns))
        self._finished = True
        if self._telemetry is not None:
            self.trace_id = self._telemetry._emit(self)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if not self._finished:
            reason = "episode not finished" if exc is None else f"{type(exc).__name__}: {exc}"
            self.abandon(reason)


class Telemetry:
    """Tracer provider for one run: resource, exporters, and the episode index.

    `Telemetry.disabled()` is the no-op path: episodes record nothing and emit nothing.
    """

    def __init__(
        self,
        *,
        run_id: str,
        spans_path: Path | None,
        otlp_endpoint: str | None = None,
        extra_exporters: Sequence[SpanExporter] = (),
        otlp_exporter: SpanExporter | None = None,
    ) -> None:
        """`spans_path`: the run's spans.jsonl (None only for tests that pass
        `extra_exporters`). `otlp_endpoint`: enables OTLP/gRPC export when set.
        `otlp_exporter` overrides the exporter built from the endpoint (tests)."""
        self.run_id = run_id
        self.index = EpisodeIndex()
        self.resource = Resource({sc.SERVICE_NAME: sc.SERVICE_NAME_VALUE, sc.RUN_ID: run_id})
        # Explicit sampler and no atexit hook: env vars must not change what is recorded.
        self.provider = TracerProvider(
            resource=self.resource, sampler=ALWAYS_ON, shutdown_on_exit=False
        )
        self.jsonl_exporter: JsonlSpanExporter | None = None
        if spans_path is not None:
            self.jsonl_exporter = JsonlSpanExporter(spans_path, self.index)
            self.provider.add_span_processor(SimpleSpanProcessor(self.jsonl_exporter))
        for exporter in extra_exporters:
            self.provider.add_span_processor(SimpleSpanProcessor(exporter))
        self.otlp_exporter: SpanExporter | None = None
        if otlp_exporter is None and otlp_endpoint is not None:
            # Imported lazily: grpc is heavy and most runs have no collector.
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )

            otlp_exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
        if otlp_exporter is not None:
            self.otlp_exporter = otlp_exporter
            self.provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
        self.tracer = self.provider.get_tracer(INSTRUMENTATION_NAME)
        self._enabled = True
        self._shut_down = False

    @classmethod
    def from_settings(cls, settings: SpecrtSettings, *, run_id: str, spans_path: Path) -> Self:
        endpoint = settings.otlp_endpoint if settings.otlp_enabled else None
        return cls(run_id=run_id, spans_path=spans_path, otlp_endpoint=endpoint)

    @classmethod
    def disabled(cls, run_id: str = "") -> Self:
        telemetry = cls(run_id=run_id, spans_path=None)
        telemetry._enabled = False
        return telemetry

    @property
    def enabled(self) -> bool:
        return self._enabled

    def episode(
        self,
        info: EpisodeInfo,
        *,
        origin_ns: int | None = None,
        wall_origin_ns: int | None = None,
    ) -> EpisodeTrace:
        """Start an episode. Pass both origins or neither (then both are taken now)."""
        if (origin_ns is None) != (wall_origin_ns is None):
            raise ValueError("pass both origin_ns and wall_origin_ns, or neither")
        if origin_ns is None or wall_origin_ns is None:
            origin_ns, wall_origin_ns = perf_counter_ns(), time_ns()
        return EpisodeTrace(
            info,
            origin_ns=origin_ns,
            wall_origin_ns=wall_origin_ns,
            telemetry=self if self._enabled else None,
        )

    def _emit(self, episode: EpisodeTrace) -> int:
        root = episode.root
        assert root.end_ns is not None
        otel_root = self.tracer.start_span(
            root.name,
            context=Context(),  # a fresh trace: never inherit an ambient current span
            kind=root.kind,
            attributes=root.attributes,
            start_time=episode.to_unix_ns(root.start_ns),
        )
        trace_id = otel_root.get_span_context().trace_id
        self.index.register(trace_id, EpisodeClock(episode.episode_key, episode.wall_origin_ns))
        try:
            for child in root.children:
                self._emit_subtree(episode, child, otel_root, root.end_ns)
            _finish_otel_span(episode, root, otel_root, root.end_ns)
        finally:
            self.index.unregister(trace_id)
        return trace_id

    def _emit_subtree(
        self,
        episode: EpisodeTrace,
        span: PendingSpan,
        parent: trace_api.Span,
        fallback_end_ns: int,
    ) -> None:
        otel_span = self.tracer.start_span(
            span.name,
            context=trace_api.set_span_in_context(parent, Context()),
            kind=span.kind,
            attributes=span.attributes,
            start_time=episode.to_unix_ns(span.start_ns),
        )
        end_ns = fallback_end_ns if span.end_ns is None else span.end_ns
        if span.end_ns is None:
            span.error = span.error or "span not ended before the episode finished"
        for child in span.children:
            self._emit_subtree(episode, child, otel_span, end_ns)
        _finish_otel_span(episode, span, otel_span, end_ns)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self.provider.force_flush(timeout_millis)

    def shutdown(self) -> None:
        if not self._shut_down:
            self._shut_down = True
            self.provider.shutdown()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.shutdown()


def _finish_otel_span(
    episode: EpisodeTrace, span: PendingSpan, otel_span: trace_api.Span, end_ns: int
) -> None:
    for lazy in span.lazy_attributes:
        otel_span.set_attributes(lazy())
    for event in span.events:
        otel_span.add_event(
            event.name, attributes=event.attributes, timestamp=episode.to_unix_ns(event.t_ns)
        )
    if span.error is not None:
        otel_span.set_status(Status(StatusCode.ERROR, span.error))
    otel_span.end(end_time=episode.to_unix_ns(end_ns))


# --- Span helpers shared by the loops ---------------------------------------------------


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def prefix_hash(
    messages: Sequence[ChatCompletionMessageParam], tools: Sequence[ChatCompletionToolParam]
) -> str:
    """sha256 hex of the stable prefix: the system message (if first) plus the tools."""
    system = messages[0] if messages and messages[0].get("role") == "system" else None
    payload = _canonical_json([system, list(tools)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def add_context_build_span(
    episode: EpisodeTrace,
    parent: PendingSpan,
    *,
    start_ns: int,
    end_ns: int,
    messages: Sequence[ChatCompletionMessageParam],
    tools: Sequence[ChatCompletionToolParam],
) -> PendingSpan:
    """`agent.context_build`. Attributes are computed lazily from `messages`, so the
    caller must not mutate that list or its dicts afterwards (the serial loop never does)."""

    def attributes() -> Attrs:
        return {
            sc.N_MESSAGES: len(messages),
            sc.PROMPT_CHARS: len(json.dumps(list(messages), separators=(",", ":"))),
            sc.PREFIX_HASH: prefix_hash(messages, tools),
        }

    return episode.add_span(
        sc.SPAN_CONTEXT_BUILD, start_ns, end_ns, parent=parent, lazy_attributes=attributes
    )


def _is_token_chunk(record: ChunkRecord) -> bool:
    """A chunk that carries generated content or a tool-call delta (not role/usage only)."""
    return any(
        bool(choice.delta.content) or bool(choice.delta.tool_calls) for choice in record.raw.choices
    )


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))


def add_chat_span(
    episode: EpisodeTrace,
    parent: PendingSpan,
    *,
    model: str,
    temperature: float,
    request_ns: int,
    end_ns: int,
    chunks: Sequence[ChunkRecord],
    finish_reason: str | None,
    usage: CompletionUsage | None,
    error: str | None = None,
) -> PendingSpan:
    """`chat {model}` (CLIENT) with `llm.ttft` and `llm.decode` children.

    `request_ns`: just before the request is sent; `end_ns`: after the stream closed.
    Chunk times are relative to the episode origin (ChunkRecord.t_ns).
    - TTFT: request sent -> first chunk carrying content or a tool-call delta.
    - Decode: that chunk -> the last chunk received (the usage chunk, if any).
    If no chunk carries a token, the first token is taken to be the last chunk, so
    decode is empty. With no chunks at all (a failed request), there are no children.
    Chunk times are clamped into [request_ns, end_ns] so children never leave the parent.

    Only the span itself is recorded now. Attributes, the `specrt.first_token` event
    and the children are filled in by a deferred step at emission, so scanning the
    chunks costs nothing on the timed path; `chunks` must not be mutated afterwards.
    """
    span = episode.add_span(
        sc.chat_span_name(model),
        request_ns,
        end_ns,
        parent=parent,
        kind=SpanKind.CLIENT,
        error=error,
    )

    def fill() -> None:
        _fill_chat_span(
            episode, span, model, temperature, request_ns, end_ns, chunks, finish_reason, usage
        )

    episode.defer(fill)
    return span


def _fill_chat_span(
    episode: EpisodeTrace,
    span: PendingSpan,
    model: str,
    temperature: float,
    request_ns: int,
    end_ns: int,
    chunks: Sequence[ChunkRecord],
    finish_reason: str | None,
    usage: CompletionUsage | None,
) -> None:
    attrs: Attrs = {
        sc.GEN_AI_OPERATION_NAME: sc.GEN_AI_OPERATION_CHAT,
        sc.GEN_AI_REQUEST_MODEL: model,
        sc.GEN_AI_REQUEST_TEMPERATURE: float(temperature),
        sc.LLM_N_CHUNKS: len(chunks),
    }
    if finish_reason:
        attrs[sc.GEN_AI_RESPONSE_FINISH_REASONS] = (finish_reason,)
    output_tokens: int | None = None
    if usage is not None:
        attrs[sc.GEN_AI_USAGE_INPUT_TOKENS] = usage.prompt_tokens
        attrs[sc.GEN_AI_USAGE_OUTPUT_TOKENS] = usage.completion_tokens
        output_tokens = usage.completion_tokens
        details = usage.prompt_tokens_details
        if details is not None and details.cached_tokens is not None:
            attrs[sc.LLM_CACHED_TOKENS] = details.cached_tokens
    span.set_attributes(attrs)
    if not chunks:
        return

    def mono(record: ChunkRecord) -> int:
        return _clamp(episode.origin_ns + record.t_ns, request_ns, end_ns)

    first = next((r for r in chunks if _is_token_chunk(r)), chunks[-1])
    first_ns, last_ns = mono(first), max(mono(first), mono(chunks[-1]))
    ttft_s = (first_ns - request_ns) / 1e9
    decode_s = (last_ns - first_ns) / 1e9
    span.set_attributes({sc.LLM_TTFT_S: ttft_s, sc.LLM_DECODE_S: decode_s})
    if output_tokens is not None and output_tokens > 1:
        span.set_attribute(sc.LLM_TPOT_S, decode_s / (output_tokens - 1))
    if _is_token_chunk(first):
        span.add_event(sc.EVENT_FIRST_TOKEN, first_ns)
    episode.add_span(sc.SPAN_LLM_TTFT, request_ns, first_ns, parent=span)
    episode.add_span(sc.SPAN_LLM_DECODE, first_ns, last_ns, parent=span)


def add_tool_span(
    episode: EpisodeTrace,
    parent: PendingSpan,
    call: ToolCall,
    *,
    start_ns: int,
    end_ns: int,
    annotations: ToolAnnotations | None,
    result: ToolResult | None,
    exception: BaseException | None = None,
    dispatch: ToolDispatch = ToolDispatch.POST_STREAM,
) -> PendingSpan:
    """`execute_tool {tool}`: executor invoked -> returned or raised.

    `annotations=None` (unknown tool) records MCP's worst-case defaults. `result=None`
    means the executor raised `exception`: outcome `cancelled` for CancelledError,
    otherwise `error`, and the injected latency is unknown so it is omitted.
    """
    span = episode.add_span(sc.execute_tool_span_name(call.name), start_ns, end_ns, parent=parent)

    def fill() -> None:
        _fill_tool_span(span, call, annotations, result, exception, dispatch)

    episode.defer(fill)  # attributes are built at emission, off the timed path
    return span


def _fill_tool_span(
    span: PendingSpan,
    call: ToolCall,
    annotations: ToolAnnotations | None,
    result: ToolResult | None,
    exception: BaseException | None,
    dispatch: ToolDispatch,
) -> None:
    notes = annotations if annotations is not None else ToolAnnotations()
    attrs: Attrs = {
        sc.GEN_AI_TOOL_NAME: call.name,
        sc.GEN_AI_TOOL_CALL_ID: call.id,
        sc.GEN_AI_TOOL_TYPE: sc.GEN_AI_TOOL_TYPE_FUNCTION,
        sc.TOOL_CALL_INDEX: call.index,
        sc.TOOL_READ_ONLY: notes.read_only,
        sc.TOOL_SIDE_EFFECTING: notes.side_effecting,
        sc.TOOL_ARGS_BYTES: len(call.arguments.encode("utf-8")),
    }
    if result is not None:
        attrs.update(
            {
                sc.TOOL_INJECTED_LATENCY_S: result.injected_latency_s,
                sc.TOOL_OUTCOME: result.outcome.value,
                sc.TOOL_DISPATCH: result.dispatch.value,
                sc.TOOL_SPECULATIVE: result.speculative,
            }
        )
        if result.outcome in (ToolOutcome.ERROR, ToolOutcome.TIMEOUT):
            content = result.content
            detail = content.get("error") if isinstance(content, dict) else None
            span.fail(str(detail) if detail is not None else result.outcome.value)
    else:
        cancelled = isinstance(exception, asyncio.CancelledError)
        outcome = ToolOutcome.CANCELLED if cancelled else ToolOutcome.ERROR
        attrs.update(
            {
                sc.TOOL_OUTCOME: outcome.value,
                sc.TOOL_DISPATCH: dispatch.value,
                sc.TOOL_SPECULATIVE: dispatch is ToolDispatch.SPECULATIVE,
            }
        )
        span.fail("cancelled" if exception is None else f"{type(exception).__name__}: {exception}")
    span.set_attributes(attrs)


def add_append_span(
    episode: EpisodeTrace, parent: PendingSpan, *, start_ns: int, end_ns: int, n_results: int
) -> PendingSpan:
    """`agent.append`: the assistant message and tool results appended to history."""
    return episode.add_span(
        sc.SPAN_APPEND, start_ns, end_ns, parent=parent, attributes={sc.N_RESULTS: n_results}
    )
