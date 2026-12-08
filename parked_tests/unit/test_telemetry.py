"""Step 1.6: semconv pins, the episode trace API, and the instrumented serial loop.

Covers phases.md "How to verify" checks 1 (span completeness, no orphans) and 2 (children
within parents, no overlap of tool spans with each other or the turn's chat span) on
episodes driven by a scripted fake model. No GPU, no network.
"""

import asyncio
import dataclasses
import json
import warnings
from time import perf_counter_ns
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from pydantic import BaseModel, ConfigDict

from specrt.config import SpecrtSettings
from specrt.loop.serial import EpisodeFailure, LoopConfig, run_serial_episode
from specrt.telemetry import semconv as sc
from specrt.telemetry.tracing import EpisodeInfo, Telemetry, prefix_hash
from specrt.tools.latency import ConstLatency, LatencyPlan
from specrt.tools.registry import ToolAnnotations, ToolError, ToolExecutor, ToolRegistry, ToolSpec
from tests.unit.test_serial_loop import USAGE, FakeStream, chunk, text_turn, tool_turn

MS = 1_000_000
SYSTEM = "You are a test agent."
USER = "Look things up."

INFO = EpisodeInfo(
    episode_key="ep-a",
    arm="serial",
    workload="test",
    task_id="t1",
    repeat=0,
    seed=7,
    git_sha="abc123",
    model="m",
    tool_call_parser="hermes",
    latency_profile="const(30ms)",
    latency_scale=1.0,
    concurrency_level=1,
)


def spin(ns):
    """Busy-wait: asyncio.sleep is ~15 ms coarse on Windows, too coarse for these tests."""
    end = perf_counter_ns() + ns
    while perf_counter_ns() < end:
        pass


class SlowStream(FakeStream):
    """FakeStream with a small gap before every chunk, so TTFT and decode are non-zero."""

    async def __aiter__(self):
        for item in self.chunks:
            spin(MS // 5)
            yield item
        if self.error:
            raise self.error


class SlowModel:
    def __init__(self, *turns):
        self.turns = list(turns)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        turn = self.turns.pop(0)
        return turn if isinstance(turn, FakeStream) else SlowStream(turn)


class KeyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str


async def lookup(state, args):
    if args.key == "missing":
        raise ToolError("no such key")
    return {"value": args.key.upper()}


async def update(state, args):
    state["updated"].append(args.key)
    return {"ok": True}


REGISTRY = ToolRegistry(
    [
        ToolSpec("lookup", "Look up.", KeyArgs, lookup, ToolAnnotations(read_only=True),
                 ConstLatency(30)),
        ToolSpec("update", "Update.", KeyArgs, update,
                 ToolAnnotations(read_only=False, destructive=False, idempotent=True),
                 ConstLatency(50)),
    ]
)  # fmt: skip


async def short_sleep(seconds):
    spin(MS // 2)  # stands in for the injected latency
    await asyncio.sleep(0)


def read_lines(path):
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    return [json.loads(line) for line in raw.decode("utf-8").splitlines()]


def by_name(lines, prefix):
    return [line for line in lines if line["name"].startswith(prefix)]


async def traced_episode(telemetry, model, info=INFO, *, finish=True):
    episode = telemetry.episode(info)
    executor = ToolExecutor(REGISTRY, {"updated": []}, LatencyPlan("k"), sleep=short_sleep)
    run = await run_serial_episode(
        model,
        LoopConfig(model="m", temperature=0.0, seed=7),
        system_prompt=SYSTEM,
        user_prompt=USER,
        tools=REGISTRY.openai_tools(),
        executor=executor,
        episode_origin_ns=episode.origin_ns,
        episode=episode,
        registry=REGISTRY,
    )
    end_ns = perf_counter_ns()
    if finish:
        n_calls = sum(len(t.tool_calls) for t in run.turns)
        episode.finish(end_ns=end_ns, success=True, n_turns=len(run.turns), n_tool_calls=n_calls)
    return run, episode


def three_turn_model():
    return SlowModel(
        tool_turn((0, "a", "lookup", '{"key": "x"}'), (1, "b", "update", '{"key": "y"}'),
                  text="\n"),
        tool_turn((0, "c", "lookup", '{"key": "missing"}')),
        text_turn("X and Y.", usage={**USAGE, "prompt_tokens_details": {"cached_tokens": 8}}),
    )  # fmt: skip


@pytest.fixture
def traced(tmp_path):
    path = tmp_path / "spans.jsonl"
    with Telemetry(run_id="run-1", spans_path=path) as telemetry:
        run, episode = asyncio.run(traced_episode(telemetry, three_turn_model()))
    return run, episode, read_lines(path)


def assert_tree_is_consistent(lines):
    """Check 1 (no orphans, one root) and check 2 (children within parents, 1 ms)."""
    ids = {line["span_id"]: line for line in lines}
    assert len(ids) == len(lines)
    roots = [line for line in lines if line["parent_span_id"] is None]
    assert [r["name"] for r in roots] == [sc.SPAN_EPISODE]
    assert len({line["trace_id"] for line in lines}) == 1
    for line in lines:
        assert line["t_start_ns"] <= line["t_end_ns"]
        if line["parent_span_id"] is None:
            continue
        parent = ids[line["parent_span_id"]]  # resolves: no orphans
        assert line["t_start_ns"] >= parent["t_start_ns"] - MS
        assert line["t_end_ns"] <= parent["t_end_ns"] + MS


def children(lines, parent):
    return [line for line in lines if line["parent_span_id"] == parent["span_id"]]


# --- semconv ----------------------------------------------------------------------------


def test_gen_ai_names_match_the_installed_semconv_package():
    from importlib.metadata import version

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 0.66b2 marks the gen_ai names deprecated (moved)
        from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as g

        chat = g.GenAiOperationNameValues.CHAT.value
        execute_tool = g.GenAiOperationNameValues.EXECUTE_TOOL.value

    assert version("opentelemetry-semantic-conventions") == sc.SEMCONV_PACKAGE_VERSION
    for name in (
        "GEN_AI_OPERATION_NAME", "GEN_AI_REQUEST_MODEL", "GEN_AI_REQUEST_TEMPERATURE",
        "GEN_AI_USAGE_INPUT_TOKENS", "GEN_AI_USAGE_OUTPUT_TOKENS",
        "GEN_AI_RESPONSE_FINISH_REASONS", "GEN_AI_TOOL_NAME", "GEN_AI_TOOL_CALL_ID",
        "GEN_AI_TOOL_TYPE",
    ):  # fmt: skip
        assert getattr(sc, name) == getattr(g, name), name
    assert chat == sc.GEN_AI_OPERATION_CHAT
    assert execute_tool == sc.execute_tool_span_name("x").split()[0]
    from opentelemetry.semconv.attributes.service_attributes import SERVICE_NAME

    assert sc.SERVICE_NAME == SERVICE_NAME


def test_specrt_names_are_namespaced_and_unique():
    values = {k: v for k, v in vars(sc).items() if k.isupper() and isinstance(v, str)}
    attrs = [v for k, v in values.items() if v.startswith("specrt.")]
    assert len(attrs) == len(set(attrs))
    assert sc.chat_span_name("Qwen/Qwen3-4B") == "chat Qwen/Qwen3-4B"
    assert sc.execute_tool_span_name("get_order") == "execute_tool get_order"
    assert sc.speculate_span_name("get_order") == "speculate get_order"


# --- span tree from the instrumented serial loop -----------------------------------------


def test_span_tree_shape_and_completeness(traced):
    run, _, lines = traced
    assert_tree_is_consistent(lines)
    (root,) = by_name(lines, sc.SPAN_EPISODE)
    turns = sorted(by_name(lines, sc.SPAN_TURN), key=lambda s: s["attributes"][sc.TURN_INDEX])
    assert len(turns) == len(run.turns) == 3
    assert all(t["parent_span_id"] == root["span_id"] for t in turns)
    expected_tools = [["execute_tool lookup", "execute_tool update"], ["execute_tool lookup"], []]
    for turn, tools in zip(turns, expected_tools, strict=True):
        names = [c["name"] for c in children(lines, turn)]
        assert names == [sc.SPAN_CONTEXT_BUILD, "chat m", *tools, sc.SPAN_APPEND]
        (chat,) = [c for c in children(lines, turn) if c["name"] == "chat m"]
        assert [c["name"] for c in children(lines, chat)] == [sc.SPAN_LLM_TTFT, sc.SPAN_LLM_DECODE]
    assert len(by_name(lines, "execute_tool")) == sum(len(t.tool_calls) for t in run.turns)
    # Kinds and resource.
    assert {line["kind"] for line in lines if line["name"] != "chat m"} == {"INTERNAL"}
    assert {line["kind"] for line in by_name(lines, "chat ")} == {"CLIENT"}
    assert all(line["resource"] == {"service.name": "specrt", "specrt.run_id": "run-1"}
               for line in lines)  # fmt: skip
    assert {line["episode_key"] for line in lines} == {"ep-a"}


def test_episode_root_attributes(traced):
    run, episode, lines = traced
    (root,) = by_name(lines, sc.SPAN_EPISODE)
    attrs = root["attributes"]
    for key, value in INFO.attributes().items():
        assert attrs[key] == value
    assert attrs[sc.GEN_AI_REQUEST_MODEL] == "m"
    assert attrs[sc.SUCCESS] is True
    assert attrs[sc.N_TURNS] == 3 and attrs[sc.N_TOOL_CALLS] == 3
    assert attrs[sc.E2E_S] == pytest.approx(root["t_end_ns"] / 1e9)
    assert root["t_start_ns"] == 0
    assert root["start_unix_ns"] == episode.wall_origin_ns
    assert root["status"] == "UNSET"


def test_turn_context_and_append_attributes(traced):
    run, _, lines = traced
    turns = sorted(by_name(lines, sc.SPAN_TURN), key=lambda s: s["attributes"][sc.TURN_INDEX])
    assert [t["attributes"][sc.N_TOOL_CALLS] for t in turns] == [2, 1, 0]
    assert [t["attributes"][sc.IS_FINAL] for t in turns] == [False, False, True]
    builds = [children(lines, t)[0] for t in turns]
    assert [b["attributes"][sc.N_MESSAGES] for b in builds] == [2, 5, 7]
    assert all(b["attributes"][sc.PROMPT_CHARS] > 0 for b in builds)
    hashes = {b["attributes"][sc.PREFIX_HASH] for b in builds}
    assert len(hashes) == 1  # stable prefix: no volatile header
    (expected,) = hashes
    assert expected == prefix_hash([{"role": "system", "content": SYSTEM}], REGISTRY.openai_tools())
    appends = [children(lines, t)[-1] for t in turns]
    assert [a["attributes"][sc.N_RESULTS] for a in appends] == [2, 1, 0]


def test_chat_span_attributes_and_timing(traced):
    run, _, lines = traced
    chats = sorted(by_name(lines, "chat "), key=lambda s: s["t_start_ns"])
    for chat, turn, chunks in zip(chats, run.turns, run.chunks, strict=True):
        a = chat["attributes"]
        assert a[sc.GEN_AI_OPERATION_NAME] == "chat"
        assert a[sc.GEN_AI_REQUEST_MODEL] == "m"
        assert a[sc.GEN_AI_REQUEST_TEMPERATURE] == 0.0
        assert a[sc.GEN_AI_USAGE_INPUT_TOKENS] == 10
        assert a[sc.GEN_AI_USAGE_OUTPUT_TOKENS] == 3
        assert a[sc.GEN_AI_RESPONSE_FINISH_REASONS] == [turn.finish_reason]
        assert a[sc.LLM_N_CHUNKS] == len(chunks)
        ttft, decode = children(lines, chat)
        assert a[sc.LLM_TTFT_S] == pytest.approx((ttft["t_end_ns"] - ttft["t_start_ns"]) / 1e9)
        assert a[sc.LLM_DECODE_S] == pytest.approx(
            (decode["t_end_ns"] - decode["t_start_ns"]) / 1e9
        )
        assert a[sc.LLM_TPOT_S] == pytest.approx(a[sc.LLM_DECODE_S] / 2)
        assert a[sc.LLM_TTFT_S] > 0 and a[sc.LLM_DECODE_S] > 0
        # TTFT: request sent -> first content/tool-call chunk; decode ends at the last chunk.
        first = next(
            c
            for c in chunks
            if c.raw.choices
            and (c.raw.choices[0].delta.content or c.raw.choices[0].delta.tool_calls)
        )
        assert ttft["t_start_ns"] == chat["t_start_ns"]
        assert ttft["t_end_ns"] == decode["t_start_ns"] == first.t_ns
        assert decode["t_end_ns"] == chunks[-1].t_ns
        (event,) = chat["events"]
        assert event == {"name": sc.EVENT_FIRST_TOKEN, "t_ns": first.t_ns, "attributes": {}}
        # TurnRecord timing is the same clock reading as the span times.
        assert chat["t_end_ns"] / 1e9 == pytest.approx(turn.llm_end_s, abs=1e-9)
    assert sc.LLM_CACHED_TOKENS not in chats[0]["attributes"]  # not reported
    assert chats[2]["attributes"][sc.LLM_CACHED_TOKENS] == 8


def test_tool_span_attributes(traced):
    run, _, lines = traced
    tools = sorted(by_name(lines, "execute_tool"), key=lambda s: s["t_start_ns"])
    results = [r for t in run.turns for r in t.tool_results]
    calls = [c for t in run.turns for c in t.tool_calls]
    for span, call, result in zip(tools, calls, results, strict=True):
        a = span["attributes"]
        assert a[sc.GEN_AI_TOOL_NAME] == call.name
        assert a[sc.GEN_AI_TOOL_CALL_ID] == call.id
        assert a[sc.GEN_AI_TOOL_TYPE] == "function"
        assert a[sc.TOOL_CALL_INDEX] == call.index
        assert a[sc.TOOL_INJECTED_LATENCY_S] == result.injected_latency_s
        assert a[sc.TOOL_OUTCOME] == result.outcome.value
        assert a[sc.TOOL_DISPATCH] == "post_stream"
        assert a[sc.TOOL_SPECULATIVE] is False
        assert a[sc.TOOL_ARGS_BYTES] == len(call.arguments.encode())
    assert [t["attributes"][sc.TOOL_CALL_INDEX] for t in tools] == [0, 1, 0]
    assert [t["attributes"][sc.TOOL_READ_ONLY] for t in tools] == [True, False, True]
    assert [t["attributes"][sc.TOOL_SIDE_EFFECTING] for t in tools] == [False, True, False]
    assert [t["attributes"][sc.TOOL_INJECTED_LATENCY_S] for t in tools] == [0.03, 0.05, 0.03]
    assert [t["status"] for t in tools] == ["UNSET", "UNSET", "ERROR"]  # ToolError -> ERROR
    assert [t["attributes"][sc.TOOL_OUTCOME] for t in tools] == ["ok", "ok", "error"]


def test_serial_tool_spans_do_not_overlap_each_other_or_the_chat(traced):
    _, _, lines = traced
    for turn in by_name(lines, sc.SPAN_TURN):
        kids = children(lines, turn)
        ordered = sorted(kids, key=lambda s: s["t_start_ns"])
        assert [k["name"] for k in ordered] == [k["name"] for k in kids]
        # Within a serial turn every child ends before the next begins.
        for before, after in zip(ordered, ordered[1:], strict=False):
            assert before["t_end_ns"] <= after["t_start_ns"]
        assert kids[0]["t_start_ns"] == turn["t_start_ns"]
        assert kids[-1]["t_end_ns"] == turn["t_end_ns"]


def test_turn_records_match_span_times(traced):
    run, _, lines = traced
    turns = sorted(by_name(lines, sc.SPAN_TURN), key=lambda s: s["attributes"][sc.TURN_INDEX])
    for span, record in zip(turns, run.turns, strict=True):
        assert span["t_start_ns"] / 1e9 == pytest.approx(record.start_s, abs=1e-9)
        assert span["t_end_ns"] / 1e9 == pytest.approx(record.end_s, abs=1e-9)
    for a, b in zip(turns, turns[1:], strict=False):
        assert a["t_end_ns"] <= b["t_start_ns"]


def test_relative_and_unix_times_agree_on_every_line(traced):
    _, episode, lines = traced
    for line in lines:
        assert line["start_unix_ns"] - line["t_start_ns"] == episode.wall_origin_ns
        assert line["end_unix_ns"] - line["t_end_ns"] == episode.wall_origin_ns
        for event in line["events"]:
            assert 0 <= event["t_ns"] - line["t_start_ns"] <= line["t_end_ns"] - line["t_start_ns"]


def test_concurrent_episodes_have_separate_complete_traces(tmp_path):
    path = tmp_path / "spans.jsonl"
    info_b = dataclasses.replace(INFO, episode_key="ep-b", task_id="t2")

    async def both(telemetry):
        return await asyncio.gather(
            traced_episode(telemetry, three_turn_model()),
            traced_episode(telemetry, three_turn_model(), info_b),
        )

    with Telemetry(run_id="run-1", spans_path=path) as telemetry:
        (_, ep_a), (_, ep_b) = asyncio.run(both(telemetry))
        assert len(telemetry.index) == 0  # unregistered after emission
    lines = read_lines(path)
    assert ep_a.trace_id != ep_b.trace_id
    for episode in (ep_a, ep_b):
        mine = [line for line in lines if int(line["trace_id"], 16) == episode.trace_id]
        assert {line["episode_key"] for line in mine} == {episode.episode_key}
        assert_tree_is_consistent(mine)
        assert len(by_name(mine, sc.SPAN_TURN)) == 3


# --- failure paths and the no-op path ----------------------------------------------------


def test_stream_failure_marks_turn_and_chat_as_errors(tmp_path):
    path = tmp_path / "spans.jsonl"
    model = SlowModel(
        tool_turn((0, "a", "lookup", '{"key": "x"}')),
        SlowStream([chunk({"role": "assistant"}), chunk({"content": "Hal"})],
                   ConnectionError("dropped")),
    )  # fmt: skip
    with (
        Telemetry(run_id="run-1", spans_path=path) as telemetry,
        pytest.raises(EpisodeFailure),
        telemetry.episode(INFO) as episode,
    ):
        executor = ToolExecutor(REGISTRY, {}, LatencyPlan("k"), sleep=short_sleep)
        asyncio.run(
            run_serial_episode(
                model,
                LoopConfig(model="m"),
                system_prompt=SYSTEM,
                user_prompt=USER,
                tools=REGISTRY.openai_tools(),
                executor=executor,
                episode_origin_ns=episode.origin_ns,
                episode=episode,
                registry=REGISTRY,
            )
        )
    lines = read_lines(path)
    assert_tree_is_consistent(lines)
    (root,) = by_name(lines, sc.SPAN_EPISODE)
    assert root["status"] == "ERROR"
    turns = sorted(by_name(lines, sc.SPAN_TURN), key=lambda s: s["attributes"][sc.TURN_INDEX])
    assert [t["status"] for t in turns] == ["UNSET", "ERROR"]
    failed_chat = children(lines, turns[1])[-1]
    assert failed_chat["name"] == "chat m" and failed_chat["status"] == "ERROR"
    assert failed_chat["attributes"][sc.LLM_N_CHUNKS] == 2


def test_unknown_tool_gets_worst_case_annotations(tmp_path):
    path = tmp_path / "spans.jsonl"
    model = SlowModel(tool_turn((0, "a", "nope", "{}")), text_turn("ok"))
    with Telemetry(run_id="run-1", spans_path=path) as telemetry:
        asyncio.run(traced_episode(telemetry, model))
    (tool,) = by_name(read_lines(path), "execute_tool")
    a = tool["attributes"]
    assert (a[sc.TOOL_READ_ONLY], a[sc.TOOL_SIDE_EFFECTING]) == (False, True)
    assert a[sc.TOOL_OUTCOME] == "error" and tool["status"] == "ERROR"


def test_no_spans_without_an_episode_and_with_disabled_telemetry(tmp_path):
    telemetry = Telemetry.disabled()
    run, episode = asyncio.run(traced_episode(telemetry, three_turn_model()))
    assert len(run.turns) == 3
    assert episode.recording is False and episode.trace_id is None
    assert list(tmp_path.iterdir()) == []


def test_loop_argument_checks(tmp_path):
    with Telemetry(run_id="r", spans_path=tmp_path / "s.jsonl") as telemetry:
        episode = telemetry.episode(INFO)
        executor = ToolExecutor(REGISTRY, {}, LatencyPlan("k"))
        kwargs = dict(system_prompt=SYSTEM, user_prompt=USER, tools=[], executor=executor)
        with pytest.raises(ValueError, match="origin"):
            asyncio.run(run_serial_episode(SlowModel(), LoopConfig(model="m"), **kwargs,
                                           episode_origin_ns=episode.origin_ns + 1,
                                           episode=episode, registry=REGISTRY))  # fmt: skip
        with pytest.raises(ValueError, match="registry"):
            asyncio.run(run_serial_episode(SlowModel(), LoopConfig(model="m"), **kwargs,
                                           episode_origin_ns=episode.origin_ns,
                                           episode=episode))  # fmt: skip
        episode.abandon("test")


# --- the episode trace API ----------------------------------------------------------------


class Collect(SpanExporter):
    def __init__(self):
        self.spans = []

    def export(self, spans):
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS


def test_explicit_times_use_the_monotonic_mapping_not_the_otel_clock(tmp_path):
    collect = Collect()
    telemetry = Telemetry(run_id="r", spans_path=None, extra_exporters=[collect])
    episode = telemetry.episode(INFO, origin_ns=1_000, wall_origin_ns=5_000_000_000)
    turn = episode.span(sc.SPAN_TURN, 1_500)
    episode.add_span("child", 1_600, 1_700, parent=turn, attributes={"k": 1})
    turn.end(1_800)
    e2e = episode.finish(end_ns=2_000, success=None, n_turns=1, n_tool_calls=0, error="boom")
    telemetry.shutdown()
    assert e2e == pytest.approx(1e-6)
    times = {s.name: (s.start_time, s.end_time) for s in collect.spans}
    assert times == {
        sc.SPAN_EPISODE: (5_000_000_000, 5_000_001_000),
        sc.SPAN_TURN: (5_000_000_500, 5_000_000_800),
        "child": (5_000_000_600, 5_000_000_700),
    }
    # Children are exported before their parents; the root is last.
    assert [s.name for s in collect.spans] == ["child", sc.SPAN_TURN, sc.SPAN_EPISODE]
    root = collect.spans[-1]
    assert root.attributes[sc.SUCCESS] is False
    assert root.status.status_code.name == "ERROR"
    with pytest.raises(RuntimeError):
        episode.finish(success=True, n_turns=0, n_tool_calls=0)


def test_unended_spans_are_closed_with_an_error_on_abandon():
    collect = Collect()
    telemetry = Telemetry(run_id="r", spans_path=None, extra_exporters=[collect])
    with pytest.raises(KeyError), telemetry.episode(INFO, origin_ns=0, wall_origin_ns=10) as ep:
        ep.span(sc.SPAN_TURN, 5)
        raise KeyError("stop")
    (turn,) = [s for s in collect.spans if s.name == sc.SPAN_TURN]
    root = collect.spans[-1]
    assert turn.end_time == root.end_time
    assert turn.status.status_code.name == "ERROR"
    assert "KeyError" in root.status.description


def test_episode_origins_must_be_given_together():
    telemetry = Telemetry.disabled()
    with pytest.raises(ValueError):
        telemetry.episode(INFO, origin_ns=1)


def test_otlp_path_is_constructible_without_network(tmp_path):
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

    settings = SpecrtSettings(otlp_enabled=True, otlp_endpoint="http://127.0.0.1:4317")
    telemetry = Telemetry.from_settings(settings, run_id="r", spans_path=tmp_path / "s.jsonl")
    assert isinstance(telemetry.otlp_exporter, OTLPSpanExporter)
    assert telemetry.jsonl_exporter is not None
    telemetry.shutdown()  # nothing was recorded, so nothing is sent

    off = Telemetry.from_settings(SpecrtSettings(), run_id="r", spans_path=tmp_path / "t.jsonl")
    assert off.otlp_exporter is None
    off.shutdown()


def test_dual_export_sends_the_same_spans_to_the_otlp_slot(tmp_path):
    collect = Collect()
    path = tmp_path / "spans.jsonl"
    with Telemetry(run_id="run-1", spans_path=path, otlp_exporter=collect) as telemetry:
        asyncio.run(traced_episode(telemetry, three_turn_model()))
    lines = read_lines(path)
    assert sorted(s.name for s in collect.spans) == sorted(line["name"] for line in lines)
    assert {s.resource.attributes["specrt.run_id"] for s in collect.spans} == {"run-1"}
