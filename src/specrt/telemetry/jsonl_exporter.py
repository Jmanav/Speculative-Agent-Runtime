"""SpanExporter that writes spans.jsonl (source of truth; see ADR 0002).

phases.md step 1.6; the line schema is ADR 0006:

    {"name", "kind", "trace_id", "span_id", "parent_span_id", "episode_key",
     "t_start_ns", "t_end_ns", "start_unix_ns", "end_unix_ns", "status",
     "attributes", "events": [{"name", "t_ns", "attributes"}], "resource"}

`episode_key` and the episode-relative times are top-level on every line, child spans
included, so analysis never has to walk the tree to place a span on the time axis.

Which episode a span belongs to is looked up by its trace ID in an `EpisodeIndex`
(one trace per episode, ADR 0006). The tracing layer registers a trace when it starts
emitting an episode and unregisters it once the root has been exported. Nothing here
assumes one episode at a time: concurrent episodes (Phase 7) are separate entries, and
spans of different traces may arrive in any interleaving.

Relative times are `unix_ns - wall_origin_ns`. The tracing layer creates every span
with `unix_ns = wall_origin_ns + (perf_counter_ns() - origin_ns)`, so the relative time
is exactly the monotonic offset from the episode origin, the same axis as chunks.jsonl.

Durability: use with `SimpleSpanProcessor`. Each export call writes its lines and
flushes, so the OS has them even if the process is killed. There is no fsync: spans of
an episode whose summary line in episodes.jsonl is missing are ignored by analysis.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import format_span_id, format_trace_id
from opentelemetry.util.types import Attributes

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpisodeClock:
    """Where a trace sits on the episode time axis."""

    episode_key: str
    wall_origin_ns: int  # time.time_ns() taken together with the episode's origin_ns


class EpisodeIndex:
    """Thread-safe map trace_id -> EpisodeClock, shared by the tracer and the exporter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clocks: dict[int, EpisodeClock] = {}

    def register(self, trace_id: int, clock: EpisodeClock) -> None:
        with self._lock:
            existing = self._clocks.get(trace_id)
            if existing is not None and existing != clock:
                raise ValueError(f"trace {format_trace_id(trace_id)} is already registered")
            self._clocks[trace_id] = clock

    def unregister(self, trace_id: int) -> None:
        with self._lock:
            self._clocks.pop(trace_id, None)

    def get(self, trace_id: int) -> EpisodeClock | None:
        with self._lock:
            return self._clocks.get(trace_id)

    def __len__(self) -> int:
        with self._lock:
            return len(self._clocks)


def _json_attributes(attributes: Attributes) -> dict[str, Any]:
    # Sequence attribute values are tuples in the SDK; JSON wants lists.
    return {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in (attributes or {}).items()
    }


def _relative(unix_ns: int | None, clock: EpisodeClock | None) -> int | None:
    if unix_ns is None or clock is None:
        return None
    return unix_ns - clock.wall_origin_ns


def span_to_line(span: ReadableSpan, clock: EpisodeClock | None) -> dict[str, Any]:
    """One spans.jsonl line. Fields that need the episode are null if `clock` is None."""
    context = span.context
    if context is None:  # cannot happen for SDK spans; keeps mypy and odd exporters honest
        raise ValueError(f"span {span.name!r} has no span context")
    return {
        "name": span.name,
        "kind": span.kind.name,
        "trace_id": format_trace_id(context.trace_id),
        "span_id": format_span_id(context.span_id),
        "parent_span_id": None if span.parent is None else format_span_id(span.parent.span_id),
        "episode_key": None if clock is None else clock.episode_key,
        "t_start_ns": _relative(span.start_time, clock),
        "t_end_ns": _relative(span.end_time, clock),
        "start_unix_ns": span.start_time,
        "end_unix_ns": span.end_time,
        "status": span.status.status_code.name,
        "attributes": _json_attributes(span.attributes),
        "events": [
            {
                "name": event.name,
                "t_ns": _relative(event.timestamp, clock),
                "attributes": _json_attributes(event.attributes),
            }
            for event in span.events
        ],
        "resource": _json_attributes(span.resource.attributes),
    }


class JsonlSpanExporter(SpanExporter):
    """Appends one JSON line per span to `path`. Meant for `SimpleSpanProcessor`."""

    def __init__(self, path: Path, index: EpisodeIndex) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8", newline="\n")
        self._index = index
        self._lock = threading.Lock()
        self._closed = False

    @property
    def index(self) -> EpisodeIndex:
        return self._index

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = []
        for span in spans:
            clock = None if span.context is None else self._index.get(span.context.trace_id)
            if clock is None:
                logger.warning(
                    "span %r has no registered episode; episode fields are null", span.name
                )
            lines.append(json.dumps(span_to_line(span, clock), separators=(",", ":")) + "\n")
        with self._lock:
            if self._closed:
                return SpanExportResult.FAILURE
            try:
                self._file.writelines(lines)
                self._file.flush()
            except OSError:
                logger.exception("could not write spans.jsonl")
                return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        with self._lock:
            if not self._closed:
                self._file.flush()
        return True

    def shutdown(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._file.close()
