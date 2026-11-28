"""JsonlSpanExporter: the ADR 0006 spans.jsonl line schema and trace -> episode mapping."""

import json
import re

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.trace import SpanKind, Status, StatusCode

from specrt.telemetry.jsonl_exporter import EpisodeClock, EpisodeIndex, JsonlSpanExporter

KEYS = {
    "name", "kind", "trace_id", "span_id", "parent_span_id", "episode_key", "t_start_ns",
    "t_end_ns", "start_unix_ns", "end_unix_ns", "status", "attributes", "events", "resource",
}  # fmt: skip
HEX32 = re.compile(r"^[0-9a-f]{32}$")
HEX16 = re.compile(r"^[0-9a-f]{16}$")
RESOURCE = {"service.name": "specrt", "specrt.run_id": "run-x"}


def setup(path):
    index = EpisodeIndex()
    exporter = JsonlSpanExporter(path, index)
    provider = TracerProvider(resource=Resource(RESOURCE), shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return index, exporter, provider, provider.get_tracer("test")


def read(path):
    raw = path.read_bytes()
    assert b"\r" not in raw  # LF line endings, even on Windows
    assert raw.endswith(b"\n")
    return [json.loads(line) for line in raw.decode("utf-8").split("\n") if line]


def child_of(tracer, name, parent, start, **kwargs):
    context = trace_api.set_span_in_context(parent, Context())
    return tracer.start_span(name, context=context, start_time=start, **kwargs)


def test_every_line_has_the_adr_0006_schema(tmp_path):
    path = tmp_path / "out" / "spans.jsonl"  # parent directory is created
    index, exporter, provider, tracer = setup(path)
    wall = 1_795_000_000_000_000_000
    root = tracer.start_span("agent.episode", context=Context(), start_time=wall)
    index.register(root.get_span_context().trace_id, EpisodeClock("ep-1", wall))
    chat = child_of(tracer, "chat m", root, wall + 100, kind=SpanKind.CLIENT,
                    attributes={"gen_ai.response.finish_reasons": ("stop",), "n": 3})  # fmt: skip
    chat.add_event("specrt.first_token", {"index": 0}, timestamp=wall + 150)
    grandchild = child_of(tracer, "llm.ttft", chat, wall + 100)
    grandchild.end(end_time=wall + 150)
    chat.set_status(Status(StatusCode.ERROR, "boom"))
    chat.end(end_time=wall + 400)
    root.end(end_time=wall + 1_000)
    provider.shutdown()

    lines = read(path)
    assert [line["name"] for line in lines] == ["llm.ttft", "chat m", "agent.episode"]
    for line in lines:
        assert set(line) == KEYS
        assert HEX32.match(line["trace_id"]) and HEX16.match(line["span_id"])
        assert line["episode_key"] == "ep-1"
        assert line["resource"] == RESOURCE
        assert line["t_start_ns"] == line["start_unix_ns"] - wall
        assert line["t_end_ns"] == line["end_unix_ns"] - wall
    ttft, chat_line, root_line = lines
    assert root_line["parent_span_id"] is None
    assert chat_line["parent_span_id"] == root_line["span_id"]
    assert ttft["parent_span_id"] == chat_line["span_id"]
    assert (ttft["t_start_ns"], ttft["t_end_ns"]) == (100, 150)
    assert (root_line["t_start_ns"], root_line["t_end_ns"]) == (0, 1_000)
    assert chat_line["kind"] == "CLIENT" and root_line["kind"] == "INTERNAL"
    assert chat_line["status"] == "ERROR" and root_line["status"] == "UNSET"
    assert chat_line["attributes"] == {"gen_ai.response.finish_reasons": ["stop"], "n": 3}
    assert chat_line["events"] == [
        {"name": "specrt.first_token", "t_ns": 150, "attributes": {"index": 0}}
    ]


def test_two_interleaved_episodes_map_by_trace_id(tmp_path):
    path = tmp_path / "spans.jsonl"
    index, _, provider, tracer = setup(path)
    wall_a, wall_b = 10_000, 50_000
    root_a = tracer.start_span("agent.episode", context=Context(), start_time=wall_a)
    index.register(root_a.get_span_context().trace_id, EpisodeClock("ep-a", wall_a))
    root_b = tracer.start_span("agent.episode", context=Context(), start_time=wall_b)
    index.register(root_b.get_span_context().trace_id, EpisodeClock("ep-b", wall_b))
    # Interleave child creation and ending across the two traces.
    a1 = child_of(tracer, "a1", root_a, wall_a + 1)
    b1 = child_of(tracer, "b1", root_b, wall_b + 2)
    a1_child = child_of(tracer, "a1.x", a1, wall_a + 3)
    b1.end(end_time=wall_b + 20)
    a1_child.end(end_time=wall_a + 4)
    root_b.end(end_time=wall_b + 30)
    index.unregister(root_b.get_span_context().trace_id)
    a1.end(end_time=wall_a + 10)
    root_a.end(end_time=wall_a + 40)
    provider.shutdown()

    lines = read(path)
    assert [line["name"] for line in lines] == [
        "b1",
        "a1.x",
        "agent.episode",
        "a1",
        "agent.episode",
    ]
    expected = {"a1": ("ep-a", 1, 10), "a1.x": ("ep-a", 3, 4), "b1": ("ep-b", 2, 20)}
    for line in lines:
        if line["name"] in expected:
            assert (line["episode_key"], line["t_start_ns"], line["t_end_ns"]) == expected[
                line["name"]
            ]
    roots = {line["episode_key"]: line for line in lines if line["parent_span_id"] is None}
    assert roots["ep-a"]["t_end_ns"] == 40 and roots["ep-b"]["t_end_ns"] == 30
    for line in lines:  # every parent id resolves within its own trace
        if line["parent_span_id"] is not None:
            (parent,) = [p for p in lines if p["span_id"] == line["parent_span_id"]]
            assert parent["trace_id"] == line["trace_id"]
            assert parent["episode_key"] == line["episode_key"]


def test_unregistered_trace_writes_null_episode_fields(tmp_path):
    path = tmp_path / "spans.jsonl"
    _, _, provider, tracer = setup(path)
    span = tracer.start_span("stray", context=Context(), start_time=5)
    span.add_event("e", timestamp=6)
    span.end(end_time=7)
    provider.shutdown()
    (line,) = read(path)
    assert line["episode_key"] is None
    assert line["t_start_ns"] is None and line["t_end_ns"] is None
    assert (line["start_unix_ns"], line["end_unix_ns"]) == (5, 7)
    assert line["events"][0]["t_ns"] is None


def test_appends_across_exporters_and_refuses_after_shutdown(tmp_path):
    path = tmp_path / "spans.jsonl"
    for name in ("first", "second"):
        _, _, provider, tracer = setup(path)
        tracer.start_span(name, context=Context(), start_time=1).end(end_time=2)
        provider.shutdown()
    assert [line["name"] for line in read(path)] == ["first", "second"]

    index = EpisodeIndex()
    exporter = JsonlSpanExporter(path, index)
    assert exporter.force_flush() is True
    exporter.shutdown()
    exporter.shutdown()  # idempotent
    assert exporter.export([]) is SpanExportResult.FAILURE
    assert exporter.force_flush() is True


def test_index_rejects_conflicting_registration():
    index = EpisodeIndex()
    index.register(1, EpisodeClock("a", 0))
    index.register(1, EpisodeClock("a", 0))  # same clock: fine
    with pytest.raises(ValueError):
        index.register(1, EpisodeClock("b", 0))
    index.unregister(1)
    index.unregister(1)  # idempotent
    assert len(index) == 0 and index.get(1) is None
