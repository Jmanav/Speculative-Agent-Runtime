"""Conformance fixtures use synthetic client receive times in nanoseconds."""

import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

from tests.conformance.probe_stream import (
    CUSTOMER_CALL,
    ORDER_CALLS,
    PROBES,
    ChunkRecord,
    ProbeResult,
    analyze_result,
    run_one_probe,
)


def call(index, name, args):
    return {"index": index, "id": f"call-{index}", "name": name, "arguments": json.dumps(args)}


def score(name, deltas, *, finish="tool_calls"):
    chunks = [ChunkRecord(100 * i, i, **delta) for i, delta in enumerate(deltas)]
    chunks.append(ChunkRecord(100 * len(chunks), len(chunks), finish_reason=finish))
    result = ProbeResult(
        name, "fixture", "fixture", chunks=chunks, stream_end_ns=chunks[-1].t_ns + 10
    )
    analyze_result(result)
    return result


@pytest.mark.parametrize(("name", "_prompt", "expected"), PROBES)
def test_five_fixed_tasks(name, _prompt, expected):
    # Equivalent permutations of independent calls should score identically.
    deltas = [{"tool_calls": [call(i, *task)]} for i, task in enumerate(reversed(expected))]
    if name == "call_then_text":
        deltas.append({"content": "Lookup requested."})
    result = score(name, deltas)
    assert result.task_success, result.failures
    for i, detail in enumerate(result.per_call_detail):
        assert detail["ready_ns"] == 100 * i
        assert detail["window_to_stream_end_ns"] == result.stream_end_ns - 100 * i
    if len(expected) > 1:
        assert result.per_call_detail[0]["classification"] == "atomic_per_call"
        assert result.per_call_detail[-1]["window_to_last_payload_ns"] == 0


@pytest.mark.parametrize(
    ("suffix", "mode"), [('"ORD-999"}', "incremental"), ('"ORD-001"', "broken")]
)
def test_interleaved_wrong_id_or_truncated_json(suffix, mode):
    result = score(
        "two_calls",
        [
            {"tool_calls": [{"index": 0, "id": "a", "name": "get_", "arguments": '{"order_id":'}]},
            {"tool_calls": [call(1, *ORDER_CALLS[1])]},
            {"tool_calls": [{"index": 0, "name": "order", "arguments": suffix}]},
        ],
    )
    assert result.args_mode == mode
    assert not result.task_success
    assert result.per_call_detail[0]["ready_ns"] == (200 if mode == "incremental" else None)


def test_extra_call_early_text_and_incomplete_finish_fail():
    first = {"tool_calls": [call(0, *CUSTOMER_CALL)]}
    assert not score("single_call", [first, {"tool_calls": [call(1, *CUSTOMER_CALL)]}]).task_success
    assert not score("call_then_text", [{"content": "Lookup requested."}, first]).task_success
    incomplete = score("single_call", [first], finish="length")
    assert incomplete.args_mode == "broken"
    assert incomplete.per_call_detail[0]["window_to_stream_end_ns"] is None


def test_sdk_stream_records_raw_usage_and_finish():
    async def exercise():
        tc = {
            "index": 0,
            "id": "a",
            "type": "function",
            "function": {"name": CUSTOMER_CALL[0], "arguments": json.dumps(CUSTOMER_CALL[1])},
        }
        base = {
            "id": "fixture",
            "model": "fixture",
            "created": 1,
            "object": "chat.completion.chunk",
        }
        data = [
            {**base, "choices": [{"index": 0, "delta": {"tool_calls": [tc]}}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            {
                **base,
                "choices": [],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        ]
        wire = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in data) + "data: [DONE]\n\n"
        transport = httpx.MockTransport(
            lambda _: httpx.Response(200, text=wire, headers={"Content-Type": "text/event-stream"})
        )
        async with AsyncOpenAI(
            api_key="fixture",
            base_url="http://fixture/v1",
            http_client=httpx.AsyncClient(transport=transport),
        ) as client:
            result = await run_one_probe(client, "fixture", "fixture", "single_call", "lookup", 0)
        analyze_result(result)
        assert result.task_success
        assert [c.raw for c in result.chunks] == data
        assert result.per_call_detail[0]["classification"] == "end_of_message"
        assert result.per_call_detail[0]["window_to_last_payload_ns"] == 0
        assert result.stream_end_ns >= result.chunks[-1].t_ns

    asyncio.run(exercise())
