"""ToolSpec schema, registry and the latency-injecting executor."""

import asyncio

import pytest
from pydantic import BaseModel, ConfigDict

from specrt.tools.latency import ConstLatency, LatencyPlan
from specrt.tools.registry import (
    ToolAnnotations,
    ToolError,
    ToolExecutor,
    ToolRegistry,
    ToolSpec,
)
from specrt.types import ToolCall, ToolDispatch, ToolOutcome


class EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


async def echo(state, args):
    if args.text == "boom":
        raise ToolError("no booms allowed")
    state.append(args.text)
    return {"echo": args.text}


ECHO = ToolSpec("echo", "Echo text.", EchoArgs, echo, ToolAnnotations(), ConstLatency(40))


def call(arguments='{"text": "hi"}', name="echo"):
    return ToolCall(id="c1", name=name, arguments=arguments, index=0)


def executor(state, sleeps, scale=1.0):
    async def fake_sleep(seconds):
        sleeps.append(seconds)

    ticks = iter(range(0, 10**12, 10**6))  # 1 ms per clock read
    return ToolExecutor(
        ToolRegistry([ECHO]),
        state,
        LatencyPlan("key", scale=scale),
        sleep=fake_sleep,
        clock_ns=ticks.__next__,
    )


def test_annotation_defaults_follow_mcp():
    ann = ToolAnnotations()
    assert (ann.read_only, ann.destructive, ann.idempotent, ann.open_world) == (
        False,
        True,
        False,
        True,
    )
    assert ann.side_effecting
    assert not ToolAnnotations(read_only=True).side_effecting


def test_openai_schema():
    schema = ECHO.openai_schema()
    assert schema["type"] == "function"
    function = schema["function"]
    assert function["name"] == "echo"
    assert function["description"] == "Echo text."
    assert function["parameters"]["properties"]["text"]["type"] == "string"
    assert function["parameters"]["additionalProperties"] is False


def test_registry_rejects_duplicates_and_keeps_order():
    with pytest.raises(ValueError):
        ToolRegistry([ECHO, ECHO])
    other = ToolSpec("other", "x", EchoArgs, echo, ToolAnnotations(), ConstLatency(0))
    registry = ToolRegistry([other, ECHO])
    assert [t["function"]["name"] for t in registry.openai_tools()] == ["other", "echo"]


def test_ok_call_sleeps_then_runs():
    state, sleeps = [], []
    result = asyncio.run(executor(state, sleeps, scale=0.5).execute(call(), 0))
    assert result.outcome is ToolOutcome.OK
    assert result.content == {"echo": "hi"}
    assert state == ["hi"]
    assert sleeps == [0.02]  # 40 ms x 0.5
    assert result.injected_latency_s == 0.02
    assert result.dispatch is ToolDispatch.POST_STREAM
    assert result.duration_s == pytest.approx(0.001)
    assert (result.call_id, result.name, result.speculative) == ("c1", "echo", False)


@pytest.mark.parametrize(
    "bad_call",
    [call('{"text": 5}'), call('{"text": "hi", "extra": 1}'), call("{}"), call(name="nope")],
)
def test_invalid_calls_fail_fast_without_latency(bad_call):
    state, sleeps = [], []
    result = asyncio.run(executor(state, sleeps).execute(bad_call, 0))
    assert result.outcome is ToolOutcome.ERROR
    assert "error" in result.content
    assert sleeps == [] and state == []
    assert result.injected_latency_s == 0.0


def test_tool_error_is_reported_after_latency():
    state, sleeps = [], []
    result = asyncio.run(executor(state, sleeps).execute(call('{"text": "boom"}'), 0))
    assert result.outcome is ToolOutcome.ERROR
    assert result.content == {"error": "no booms allowed"}
    assert sleeps == [0.04]


def test_unexpected_exception_propagates():
    async def broken(state, args):
        raise KeyError("bug")

    spec = ToolSpec("echo", "x", EchoArgs, broken, ToolAnnotations(), ConstLatency(0))
    ex = ToolExecutor(ToolRegistry([spec]), [], LatencyPlan("key"))
    with pytest.raises(KeyError):
        asyncio.run(ex.execute(call(), 0))


def test_cancellation_during_latency_has_no_side_effect():
    state = []

    async def scenario():
        ex = ToolExecutor(ToolRegistry([ECHO]), state, LatencyPlan("key"))
        task = asyncio.create_task(ex.execute(call(), 0))
        await asyncio.sleep(0.005)  # well inside the 40 ms injected latency
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert state == []
