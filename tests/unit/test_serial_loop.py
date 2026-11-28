"""Baseline serial loop against a scripted fake model (no GPU, no network)."""

import asyncio
import copy
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletionChunk
from pydantic import BaseModel, ConfigDict

from specrt.config import SpecrtSettings
from specrt.loop.serial import EpisodeFailure, LoopConfig, StopReason, run_serial_episode
from specrt.tools.latency import ConstLatency, LatencyPlan
from specrt.tools.registry import ToolAnnotations, ToolError, ToolExecutor, ToolRegistry, ToolSpec
from specrt.types import ToolOutcome

SYSTEM = "You are a test agent."
USER = "Look things up."
USAGE = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}


def chunk(delta=None, finish=None, usage=None):
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return ChatCompletionChunk.model_validate(
        {"id": "x", "model": "m", "created": 1, "object": "chat.completion.chunk",
         "choices": choices, "usage": usage}
    )  # fmt: skip


def tool_turn(*calls, text=None, usage=USAGE):
    """calls: (index, id, name, arguments), streamed in the order given."""
    chunks = [chunk({"role": "assistant"})]
    if text:
        chunks.append(chunk({"content": text}))
    for index, call_id, name, arguments in calls:
        delta = {"index": index, "id": call_id, "function": {"name": name, "arguments": ""}}
        chunks.append(chunk({"tool_calls": [delta]}))
        middle = len(arguments) // 2  # split arguments across two chunks
        for part in (arguments[:middle], arguments[middle:]):
            chunks.append(
                chunk({"tool_calls": [{"index": index, "function": {"arguments": part}}]})
            )
    return [*chunks, chunk({}, "tool_calls"), chunk(usage=usage)]


def text_turn(text, usage=USAGE):
    return [chunk({"content": text}), chunk({}, "stop"), chunk(usage=usage)]


class FakeStream:
    def __init__(self, chunks, error=None):
        self.chunks, self.error = chunks, error

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return None

    async def __aiter__(self):
        for item in self.chunks:
            yield item
        if self.error:
            raise self.error


class FakeModel:
    """Returns scripted turns and records a deep copy of every request."""

    def __init__(self, *turns):
        self.turns, self.requests = list(turns), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        turn = self.turns.pop(0)
        return turn if isinstance(turn, FakeStream) else FakeStream(turn)


class LookupArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str


async def lookup(state, args):
    if args.key == "missing":
        raise ToolError("no such key")
    state["log"].append(args.key)
    return {"key": args.key, "value": args.key.upper()}


REGISTRY = ToolRegistry(
    [ToolSpec("lookup", "Look up a key.", LookupArgs, lookup, ToolAnnotations(read_only=True),
              ConstLatency(30))]
)  # fmt: skip


def run(model, config=None, plan=None, **kwargs):
    state = {"log": [], "active": 0, "max_active": 0}

    async def tracked_sleep(seconds):
        state["active"] += 1
        state["max_active"] = max(state["max_active"], state["active"])
        await asyncio.sleep(0)
        state["active"] -= 1

    executor = ToolExecutor(REGISTRY, state, plan or LatencyPlan("k"), sleep=tracked_sleep)
    episode = asyncio.run(
        run_serial_episode(
            model,
            config or LoopConfig(model="m", seed=7),
            system_prompt=SYSTEM,
            user_prompt=USER,
            tools=REGISTRY.openai_tools(),
            executor=executor,
            episode_origin_ns=0,
            **kwargs,
        )
    )
    return episode, state


def echoed_call(call_id, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "lookup", "arguments": arguments},
    }


def test_two_turn_episode_history_and_requests():
    model = FakeModel(
        tool_turn((0, "a", "lookup", '{"key": "x"}'), (1, "b", "lookup", '{"key": "y"}'),
                  text="\n"),
        text_turn("X and Y."),
    )  # fmt: skip
    episode, state = run(model)

    assert episode.stop_reason is StopReason.FINAL
    assert episode.final_text == "X and Y."
    assert state["log"] == ["x", "y"]
    assert len(model.requests) == 2
    first, second = model.requests
    for request in model.requests:
        assert request["temperature"] == 0.0 and request["seed"] == 7
        assert request["tools"] == REGISTRY.openai_tools()
        assert request["stream"] is True
    assert first["messages"] == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER},
    ]
    assert second["messages"][:2] == first["messages"]
    assistant, tool_a, tool_b = second["messages"][2:]
    # Text and argument strings are echoed verbatim, whitespace included.
    assert assistant == {
        "role": "assistant",
        "content": "\n",
        "tool_calls": [echoed_call("a", '{"key": "x"}'), echoed_call("b", '{"key": "y"}')],
    }
    assert tool_a == {"role": "tool", "tool_call_id": "a",
                      "content": json.dumps({"key": "x", "value": "X"})}  # fmt: skip
    assert tool_b["tool_call_id"] == "b"
    assert episode.messages[-1] == {"role": "assistant", "content": "X and Y."}


def test_calls_run_one_at_a_time_in_index_order():
    # The model streams index 1 before index 0; execution must still be 0 then 1.
    model = FakeModel(
        tool_turn((1, "b", "lookup", '{"key": "second"}'), (0, "a", "lookup", '{"key": "first"}')),
        text_turn("done"),
    )
    episode, state = run(model)
    assert state["log"] == ["first", "second"]
    assert state["max_active"] == 1
    assert [r.call_id for r in episode.turns[0].tool_results] == ["a", "b"]
    tool_ids = [m["tool_call_id"] for m in model.requests[1]["messages"] if m["role"] == "tool"]
    assert tool_ids == ["a", "b"]


def test_turn_records_and_episode_wide_call_ordinals():
    plan = LatencyPlan("k", overrides={})
    model = FakeModel(
        tool_turn((0, "a", "lookup", '{"key": "x"}'), (1, "b", "lookup", '{"key": "y"}')),
        tool_turn((0, "c", "lookup", '{"key": "z"}')),
        text_turn("ok", usage={**USAGE, "prompt_tokens_details": {"cached_tokens": 8}}),
    )
    ticks = iter(range(0, 10**12, 10**6))
    episode, _ = run(model, plan=plan, clock_ns=ticks.__next__)

    assert [t.index for t in episode.turns] == [0, 1, 2]
    assert [len(t.tool_calls) for t in episode.turns] == [2, 1, 0]
    assert [t.is_final for t in episode.turns] == [False, False, True]
    assert [t.finish_reason for t in episode.turns] == ["tool_calls", "tool_calls", "stop"]
    # Ordinals continue across turns: 0, 1 in turn 0, then 2 in turn 1.
    injected = [r.injected_latency_s for t in episode.turns for r in t.tool_results]
    assert injected == [plan.sample_s("lookup", i, ConstLatency(30)) for i in range(3)]
    for turn in episode.turns:
        assert turn.start_s <= turn.llm_end_s <= turn.end_s
    assert episode.turns[0].end_s <= episode.turns[1].start_s
    assert (episode.turns[0].input_tokens, episode.turns[0].output_tokens) == (10, 3)
    assert episode.turns[0].cached_tokens is None  # not reported
    assert episode.turns[2].cached_tokens == 8
    assert [len(c) for c in episode.chunks] == [len(t) for t in (
        tool_turn((0, "a", "lookup", '{"key": "x"}'), (1, "b", "lookup", '{"key": "y"}')),
        tool_turn((0, "c", "lookup", '{"key": "z"}')),
        text_turn("ok"),
    )]  # fmt: skip


def test_max_turns_stops_without_final_answer():
    model = FakeModel(*[tool_turn((0, f"c{i}", "lookup", '{"key": "x"}')) for i in range(3)])
    episode, state = run(model, LoopConfig(model="m", max_turns=3))
    assert episode.stop_reason is StopReason.MAX_TURNS
    assert episode.final_text is None
    assert len(model.requests) == 3 and len(episode.turns) == 3
    assert state["log"] == ["x", "x", "x"]  # the last turn's tools still ran


def test_tool_errors_are_returned_to_the_model():
    model = FakeModel(
        tool_turn((0, "a", "lookup", '{"key": "missing"}'), (1, "b", "lookup", '{"bad": 1}')),
        text_turn("Sorry."),
    )
    episode, _ = run(model)
    outcomes = [r.outcome for r in episode.turns[0].tool_results]
    assert outcomes == [ToolOutcome.ERROR, ToolOutcome.ERROR]
    tool_messages = [m for m in model.requests[1]["messages"] if m["role"] == "tool"]
    assert json.loads(tool_messages[0]["content"]) == {"error": "no such key"}
    assert json.loads(tool_messages[1]["content"])["error"] == "Invalid arguments"
    assert episode.stop_reason is StopReason.FINAL


def test_volatile_header_is_off_by_default_and_changes_per_turn_when_on():
    turns = (tool_turn((0, "a", "lookup", '{"key": "x"}')), text_turn("ok"))
    model = FakeModel(*turns)
    run(model)
    assert all(r["messages"][0]["content"] == SYSTEM for r in model.requests)

    times = iter([datetime(2026, 11, 28, 9, 0, tzinfo=UTC) + timedelta(seconds=s) for s in (0, 5)])
    model = FakeModel(*turns)
    run(model, LoopConfig(model="m", realistic_volatile_header=True), wall_clock=times.__next__)
    headers = [r["messages"][0]["content"] for r in model.requests]
    assert headers[0].startswith(SYSTEM) and "2026-11-28T09:00:00+00:00" in headers[0]
    assert headers[0] != headers[1]


def test_stream_failure_keeps_completed_turns_and_partial_chunks():
    partial = [chunk({"role": "assistant"}), chunk({"content": "Hal"})]
    model = FakeModel(
        tool_turn((0, "a", "lookup", '{"key": "x"}')),
        FakeStream(partial, ConnectionError("dropped")),
    )
    with pytest.raises(EpisodeFailure) as failure:
        run(model)
    episode = failure.value.run
    assert len(episode.turns) == 1
    assert [len(c) for c in episode.chunks][1] == 2
    assert [r.raw for r in episode.chunks[1]] == partial
    assert episode.stop_reason is None


def test_rejected_request_becomes_episode_failure():
    import httpx
    from openai import BadRequestError

    class RejectingModel(FakeModel):
        async def create(self, **kwargs):
            if len(self.requests) == 1:
                request = httpx.Request("POST", "http://test/v1/chat/completions")
                response = httpx.Response(400, request=request)
                raise BadRequestError("context too long", response=response, body=None)
            return await super().create(**kwargs)

    model = RejectingModel(tool_turn((0, "a", "lookup", '{"key": "x"}')))
    with pytest.raises(EpisodeFailure, match="request failed") as failure:
        run(model)
    assert len(failure.value.run.turns) == 1
    assert failure.value.run.chunks[1] == []


def test_config_from_settings():
    settings = SpecrtSettings(model="dev-model", seed=3, max_turns=4)
    config = LoopConfig.from_settings(settings)
    assert (config.model, config.seed, config.max_turns, config.temperature) == (
        "dev-model",
        3,
        4,
        0.0,
    )
    assert config.realistic_volatile_header is False
