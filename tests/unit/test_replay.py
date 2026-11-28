"""Minimal record/replay (step 1.9) against a scripted oracle model (no GPU, no network)."""

import asyncio
import json
import random
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from openai import NOT_GIVEN, APIError
from openai.types.chat import ChatCompletionChunk

from specrt.llm.chunklog import ChunkRecord
from specrt.loop.serial import EpisodeFailure, LoopConfig, run_serial_episode
from specrt.replay import (
    CASSETTE_FORMAT,
    Cassette,
    CassetteMeta,
    CassettePlayer,
    CassetteRecorder,
    RecordingClient,
    RecordingExecutor,
    ReplayClient,
    ReplayMismatch,
    VerifyingExecutor,
    canonical_request,
    span_shape,
)
from specrt.tools.domains.shopdesk import (
    SYSTEM_PROMPT,
    WORKLOAD,
    build_registry,
    check_success,
    generate_shop,
    generate_tasks,
)
from specrt.tools.latency import LatencyPlan, latency_key

DATA_SEED = 0
CONFIG = LoopConfig(model="test-model", temperature=0.0, seed=42)
USAGE = {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}


def chunk(delta=None, finish=None, usage=None):
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return ChatCompletionChunk.model_validate(
        {"id": "x", "model": "test-model", "created": 1, "object": "chat.completion.chunk",
         "choices": choices, "usage": usage}
    )  # fmt: skip


class FakeStream:
    def __init__(self, chunks, error=None):
        self.chunks, self.error = chunks, error
        self.exited = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        self.exited = True

    async def __aiter__(self):
        for item in self.chunks:
            yield item
        if self.error:
            raise self.error


class OracleModel:
    """Plays a task's reference calls one per turn (arguments split over chunks), then
    answers with the task's facts."""

    def __init__(self, task):
        self.task = task
        self.requests = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.requests += 1
        done = sum(1 for m in kwargs["messages"] if m["role"] == "tool")
        if done < len(self.task.reference_calls):
            call = self.task.reference_calls[done]
            arguments = json.dumps(call.arguments)
            middle = len(arguments) // 2
            first = {"index": 0, "id": f"call{done}", "function": {"name": call.name}}
            chunks = [chunk({"role": "assistant"}), chunk({"tool_calls": [first]})]
            for part in (arguments[:middle], arguments[middle:]):
                delta = {"index": 0, "function": {"arguments": part}}
                chunks.append(chunk({"tool_calls": [delta]}))
            chunks.append(chunk({}, "tool_calls"))
        else:
            answer = "Here you go: " + "; ".join(group[0] for group in self.task.required_facts)
            chunks = [chunk({"content": answer[:10]}), chunk({"content": answer[10:]})]
            chunks.append(chunk({}, "stop"))
        return FakeStream([*chunks, chunk(usage=USAGE)])

    async def close(self):
        return None


def first_of_each_template():
    seen, picked = set(), []
    for task in generate_tasks(DATA_SEED):
        if task.template not in seen:
            seen.add(task.template)
            picked.append(task)
    return picked


TASKS = first_of_each_template()


def plan(task):
    return LatencyPlan(latency_key(WORKLOAD, task.task_id, 0, DATA_SEED), scale=0.0)


def record(task, model=None):
    """Record one episode; returns (cassette, run, final state)."""
    model = model or OracleModel(task)
    registry = build_registry()
    meta = CassetteMeta(
        model=CONFIG.model, synthetic=True, workload=WORKLOAD, task_id=task.task_id,
        data_seed=DATA_SEED,
    )  # fmt: skip
    recorder = CassetteRecorder(task.task_id, meta)
    clock = iter(range(1_000, 10**9, 1_000))
    client = RecordingClient(model, recorder, 0, clock_ns=lambda: next(clock))
    state = generate_shop(DATA_SEED)
    executor = RecordingExecutor(registry, state, plan(task), recorder)
    run = asyncio.run(
        run_serial_episode(
            client, CONFIG, system_prompt=SYSTEM_PROMPT, user_prompt=task.prompt,
            tools=registry.openai_tools(), executor=executor, episode_origin_ns=0,
        )
    )  # fmt: skip
    return recorder.finish(final_text=run.final_text, span_shape=["0:agent.episode"]), run, state


def replay(cassette, *, system_prompt=None, tools=None, data_seed=None, exhaust=True):
    """Replay the way the CI test does: everything comes from the cassette."""
    first = cassette.first_request
    if system_prompt is None:
        system_prompt = first["messages"][0]["content"]
    config = LoopConfig(model=first["model"], temperature=first["temperature"], seed=first["seed"])
    player = CassettePlayer(cassette)
    registry = build_registry()
    seed = cassette.meta.data_seed if data_seed is None else data_seed
    state = generate_shop(seed)
    task_plan = LatencyPlan(latency_key(WORKLOAD, cassette.meta.task_id, 0, seed), scale=0.0)
    run = asyncio.run(
        run_serial_episode(
            ReplayClient(player), config,
            system_prompt=system_prompt,
            user_prompt=first["messages"][1]["content"],
            tools=registry.openai_tools() if tools is None else tools,
            executor=VerifyingExecutor(registry, state, task_plan, player),
            episode_origin_ns=0,
        )
    )  # fmt: skip
    if exhaust:
        player.assert_exhausted()
    return run, state, player


# --- Record, save, load, replay ----------------------------------------------------


@pytest.mark.parametrize("task", TASKS, ids=[t.template for t in TASKS])
def test_recorded_episode_replays_identically(task, tmp_path):
    cassette, recorded_run, _ = record(task)
    path = tmp_path / "cassettes" / f"{task.task_id}.json"
    cassette.save(path)

    loaded = Cassette.load(path)
    run, state, player = replay(loaded)

    assert run.final_text == recorded_run.final_text == loaded.expected.final_text
    assert run.messages == recorded_run.messages
    replayed_results = [(r.name, r.outcome, r.content) for t in run.turns for r in t.tool_results]
    recorded_results = [
        (r.name, r.outcome, r.content) for t in recorded_run.turns for r in t.tool_results
    ]
    assert replayed_results == recorded_results
    assert len(loaded.tools) == len(task.reference_calls)
    assert player.llm_index == len(loaded.llm) == len(task.reference_calls) + 1
    check = check_success(task, generate_shop(DATA_SEED), state, run.final_text or "")
    assert check.success, check.reasons


def test_cassette_matches_adr_format_and_round_trips(tmp_path):
    cassette, run, _ = record(TASKS[0])
    path = tmp_path / "c.json"
    cassette.save(path)

    data = path.read_bytes()
    assert b"\r" not in data and data.endswith(b"\n")
    doc = json.loads(data.decode("utf-8"))
    assert doc["format"] == CASSETTE_FORMAT
    assert set(doc) == {"format", "episode_key", "meta", "llm", "tools", "expected"}
    assert doc["meta"]["synthetic"] is True
    adr_meta = {"model", "revision", "dtype", "gpu", "vllm_version", "parser"}
    assert adr_meta | {"recorded_unix_ns", "synthetic"} <= set(doc["meta"])
    assert all(set(item) == {"request", "chunks"} for item in doc["llm"])
    assert set(doc["tools"][0]) == {"name", "arguments", "outcome", "content"}
    assert doc["expected"] == {"final_text": run.final_text, "span_shape": ["0:agent.episode"]}

    loaded = Cassette.load(path)
    assert loaded == cassette
    assert loaded.to_json() == doc
    # The stored body is the ADR canonical body, and the raw chunks are the run's chunks
    # in the ChunkLog serialization, with their episode-relative times.
    assert loaded.llm[0].canonical == canonical_request(
        {"model": CONFIG.model, "messages": run.messages[:2],
         "tools": build_registry().openai_tools(), "temperature": 0.0, "seed": 42,
         "stream": True, "stream_options": {"include_usage": True}}
    )  # fmt: skip
    recorded = [c["raw"] for c in loaded.llm[0].chunks]
    assert recorded == [c.raw.model_dump(mode="json", exclude_unset=True) for c in run.chunks[0]]
    times = [c["t_ns"] for item in loaded.llm for c in item.chunks]
    assert times == sorted(times) and times[0] > 0


def test_load_rejects_unknown_format(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"format": "specrt-cassette/0"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported cassette format"):
        Cassette.load(path)
    path.write_text(json.dumps({"format": CASSETTE_FORMAT}), encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed"):
        Cassette.load(path)


def test_tool_content_is_snapshotted_at_record_time():
    """A tool result that aliases mutable state must not change after recording."""
    content = {"status": "processing"}
    recorder = CassetteRecorder("k", CassetteMeta(model="m"))
    result = SimpleNamespace(outcome="ok", content=content)
    recorder.record_tool("get_order", '{"order_id":"o1"}', result)
    content["status"] = "shipped"
    assert recorder.cassette.tools[0].content == {"status": "processing"}


# --- Strict matching -------------------------------------------------------------------


def test_changed_system_prompt_fails_on_first_request():
    cassette, _, _ = record(TASKS[0])
    with pytest.raises(ReplayMismatch, match=r"request #0") as info:
        replay(cassette, system_prompt=SYSTEM_PROMPT + " Be brief.")
    assert "$.messages[0].content" in str(info.value)


def test_changed_tool_schema_fails_on_first_request():
    cassette, _, _ = record(TASKS[0])
    tools = build_registry().openai_tools()
    tools[-1]["function"]["description"] += " (v2)"
    with pytest.raises(ReplayMismatch, match=r"request #0") as info:
        replay(cassette, tools=tools)
    assert f"$.tools[{len(tools) - 1}].function.description" in str(info.value)


def test_request_beyond_the_cassette_fails():
    cassette, _, _ = record(TASKS[0])
    cassette.llm.pop()  # drop the final-answer interaction
    with pytest.raises(ReplayMismatch, match="beyond the cassette"):
        replay(cassette)


def test_unconsumed_interactions_are_detected():
    cassette, _, _ = record(TASKS[0])
    cassette.llm.append(cassette.llm[0])
    cassette.tools.append(cassette.tools[0])
    with pytest.raises(ReplayMismatch, match=r"1 LLM interaction\(s\).*1 tool result\(s\)"):
        replay(cassette)
    # Nothing consumed at all.
    with pytest.raises(ReplayMismatch, match="not exhausted"):
        ReplayClient.from_cassette(cassette).assert_exhausted()


def test_tool_results_from_different_state_fail():
    cassette, _, _ = record(TASKS[0])
    with pytest.raises(ReplayMismatch, match=r"Tool call #0 (outcome|content) differs"):
        replay(cassette, data_seed=DATA_SEED + 1)


def test_tampered_recorded_tool_result_fails():
    cassette, _, _ = record(TASKS[0])
    cassette.tools[0] = replace(cassette.tools[0], content={"tampered": True})
    with pytest.raises(ReplayMismatch, match="Tool call #0 content differs"):
        replay(cassette)


# --- Canonical request body ------------------------------------------------------------

FULL = {
    "model": "m", "messages": [{"role": "user", "content": "hé"}], "tools": [],
    "temperature": 0.0, "seed": 42, "stream": True, "stream_options": {"include_usage": True},
}  # fmt: skip


def test_canonical_request_is_the_adr_formula():
    expected = json.dumps(FULL, sort_keys=True, separators=(",", ":"))
    assert canonical_request(FULL) == expected
    assert canonical_request(dict(reversed(list(FULL.items())))) == expected


def test_canonical_request_omits_absent_keys_but_keeps_explicit_none():
    without_seed = {k: v for k, v in FULL.items() if k != "seed"}
    assert '"seed"' not in canonical_request(without_seed)
    assert canonical_request({**FULL, "seed": NOT_GIVEN}) == canonical_request(without_seed)
    assert '"seed":null' in canonical_request({**FULL, "seed": None})
    assert canonical_request({**FULL, "seed": None}) != canonical_request(without_seed)


def test_canonical_request_rejects_unknown_keys():
    with pytest.raises(ValueError, match="max_tokens"):
        canonical_request({**FULL, "max_tokens": 5})


def test_recording_client_rejects_unknown_keys_before_sending():
    model = OracleModel(TASKS[0])
    client = RecordingClient(model, CassetteRecorder("k", CassetteMeta(model="m")), 0)
    with pytest.raises(ValueError):
        asyncio.run(client.chat.completions.create(**FULL, max_tokens=5))
    assert model.requests == 0


# --- Failures while recording ----------------------------------------------------------


class ScriptedModel:
    def __init__(self, outcome):
        self.outcome = outcome
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def test_failed_stream_is_recorded_and_replays_the_same_failure(tmp_path):
    stream = FakeStream([chunk({"content": "par"})], error=RuntimeError("connection reset"))
    recorder = CassetteRecorder("k", CassetteMeta(model=CONFIG.model, synthetic=True))
    client = RecordingClient(ScriptedModel(stream), recorder, 0)
    with pytest.raises(EpisodeFailure, match="connection reset") as recorded_failure:
        asyncio.run(_episode(client))
    assert stream.exited
    (interaction,) = recorder.cassette.llm
    assert interaction.error is not None and interaction.error.stage == "stream"
    assert interaction.error.type == "RuntimeError" and len(interaction.chunks) == 1

    path = tmp_path / "failed.json"
    recorder.cassette.save(path)
    assert json.loads(path.read_text(encoding="utf-8"))["llm"][0]["error"]["stage"] == "stream"
    player = CassettePlayer(Cassette.load(path))
    with pytest.raises(EpisodeFailure, match="connection reset") as replayed_failure:
        asyncio.run(_episode(ReplayClient(player)))
    assert len(replayed_failure.value.run.chunks[0]) == 1
    assert len(recorded_failure.value.run.chunks[0]) == 1
    player.assert_exhausted()


def test_rejected_request_is_recorded_and_replays_as_api_error():
    error = APIError("context too long", httpx.Request("POST", "http://x"), body=None)
    recorder = CassetteRecorder("k", CassetteMeta(model=CONFIG.model, synthetic=True))
    with pytest.raises(EpisodeFailure, match="request failed"):
        asyncio.run(_episode(RecordingClient(ScriptedModel(error), recorder, 0)))
    (interaction,) = recorder.cassette.llm
    assert interaction.chunks == [] and interaction.error.stage == "create"
    assert interaction.error.type == "APIError"

    player = CassettePlayer(Cassette.from_json(recorder.cassette.to_json()))
    with pytest.raises(EpisodeFailure, match="request failed.*context too long"):
        asyncio.run(_episode(ReplayClient(player)))
    player.assert_exhausted()


async def _episode(client):
    registry = build_registry()
    return await run_serial_episode(
        client, CONFIG, system_prompt="s", user_prompt="u", tools=registry.openai_tools(),
        executor=RecordingExecutor(
            registry, generate_shop(0), LatencyPlan("k", 0.0),
            CassetteRecorder("k", CassetteMeta(model="m")),
        ),
        episode_origin_ns=0,
    )  # fmt: skip


def test_recorded_chunk_times_are_relative_to_the_episode_origin():
    recorder = CassetteRecorder("k", CassetteMeta(model="m"))
    ticks = iter([5_000, 7_000])
    stream = FakeStream([chunk({"content": "a"}), chunk({}, "stop")])
    client = RecordingClient(ScriptedModel(stream), recorder, 4_000, clock_ns=lambda: next(ticks))

    async def consume():
        s = await client.chat.completions.create(**FULL)
        async with s:
            return [c async for c in s]

    received = asyncio.run(consume())
    assert [c["t_ns"] for c in recorder.cassette.llm[0].chunks] == [1_000, 3_000]
    expected = [ChunkRecord(0, c).raw.model_dump(mode="json", exclude_unset=True) for c in received]
    assert [c["raw"] for c in recorder.cassette.llm[0].chunks] == expected


# --- Span tree shape -------------------------------------------------------------------


def span(span_id, name, parent, start, end=None):
    return {
        "name": name, "kind": "INTERNAL", "trace_id": "t" * 32, "span_id": span_id,
        "parent_span_id": parent, "episode_key": "ep", "t_start_ns": start,
        "t_end_ns": start + 10 if end is None else end, "start_unix_ns": 10**18 + start,
        "end_unix_ns": 10**18 + start + 10, "status": "UNSET", "attributes": {}, "events": [],
        "resource": {"service.name": "specrt"},
    }  # fmt: skip


SPANS = [
    span("e", "agent.episode", None, 0, 1000),
    span("t0", "agent.turn", "e", 10, 400),
    span("cb0", "agent.context_build", "t0", 10),
    span("c0", "chat m", "t0", 20, 200),
    span("ttft0", "llm.ttft", "c0", 20),
    span("dec0", "llm.decode", "c0", 50),
    span("x0", "execute_tool get_customer", "t0", 210),
    span("x1", "execute_tool list_orders", "t0", 260),
    span("a0", "agent.append", "t0", 300),
    span("t1", "agent.turn", "e", 400, 900),
    span("c1", "chat m", "t1", 410, 800),
]

SHAPE = [
    "0:agent.episode",
    "1:agent.turn",
    "2:agent.context_build",
    "2:chat m",
    "3:llm.ttft",
    "3:llm.decode",
    "2:execute_tool get_customer",
    "2:execute_tool list_orders",
    "2:agent.append",
    "1:agent.turn",
    "2:chat m",
]


def test_span_shape_is_pre_order_by_start_time():
    assert span_shape(SPANS) == SHAPE


def test_span_shape_ignores_input_order_and_timings():
    shuffled = SPANS[:]
    random.Random(7).shuffle(shuffled)
    assert span_shape(shuffled) == SHAPE
    rescaled = [
        {**s, "t_start_ns": 3 * s["t_start_ns"] + 99, "t_end_ns": 5 * s["t_end_ns"],
         "start_unix_ns": 1, "end_unix_ns": 2}
        for s in SPANS
    ]  # fmt: skip
    assert span_shape(rescaled) == SHAPE


def test_span_shape_ties_break_by_name():
    spans = [span("r", "root", None, 0), span("b", "b", "r", 5), span("a", "a", "r", 5)]
    assert span_shape(spans) == ["0:root", "1:a", "1:b"]


def test_span_shape_rejects_orphans_mixed_episodes_and_cycles():
    with pytest.raises(ValueError, match="Orphan"):
        span_shape([*SPANS, span("o", "agent.append", "missing", 5)])
    with pytest.raises(ValueError, match="one episode"):
        span_shape([*SPANS, {**span("z", "agent.episode", None, 0), "episode_key": "other"}])
    with pytest.raises(ValueError, match="Duplicate"):
        span_shape([*SPANS, SPANS[1]])
    with pytest.raises(ValueError, match="cycle"):
        span_shape([span("p", "p", "q", 0), span("q", "q", "p", 1)])
