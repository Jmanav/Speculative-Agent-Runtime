"""Synthetic SDK streams for the Step 1.3 learner exercise."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletionChunk

from specrt.llm.client import StreamFailure, collect_stream, stream_chat
from specrt.types import ToolCall


def chunk(delta=None, finish=None, usage=None):
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return ChatCompletionChunk.model_validate(
        dict(
            id="fixture",
            model="fixture",
            created=1,
            object="chat.completion.chunk",
            choices=choices,
            usage=usage,
        )
    )


def fragment(index, name, arguments, call_id=None):
    return {"index": index, "id": call_id, "function": {"name": name, "arguments": arguments}}


def receive(chunks, error=None):
    async def fake_stream():
        for item in chunks:
            yield item
        if error:
            raise error

    ticks = iter(range(1010, 2000, 10))
    return asyncio.run(collect_stream(fake_stream(), 1000, ticks.__next__))


def test_interleaved_calls_preserve_raw_fragments_and_usage():
    chunks = [
        chunk({"role": "assistant"}),
        chunk(
            {"tool_calls": [fragment(1, "se", '{"q":', "b"), fragment(0, "get_", '{"id":', "a")]}
        ),
        chunk({"tool_calls": [fragment(1, "arch", '"tea"}')]}),
        chunk({"tool_calls": [fragment(0, "order", '"42"}')]}),
        chunk({}, "tool_calls"),
        chunk(
            usage={
                "prompt_tokens": 5,
                "completion_tokens": 4,
                "total_tokens": 9,
                "prompt_tokens_details": {"cached_tokens": 2},
            }
        ),
    ]
    result = receive(chunks)
    assert result.tool_calls == [
        ToolCall(id="a", name="get_order", arguments='{"id":"42"}', index=0),
        ToolCall(id="b", name="search", arguments='{"q":"tea"}', index=1),
    ]
    assert result.finish_reason == "tool_calls"
    assert result.usage == chunks[-1].usage
    assert [record.raw for record in result.chunks] == chunks
    assert [record.t_ns for record in result.chunks] == [10, 20, 30, 40, 50, 60]
    # Replay serialized SDK data to recover the first complete object per index.
    buffers, closed = {}, {}
    for record in result.chunks:
        raw = json.loads(record.raw.model_dump_json(exclude_unset=True))
        for choice in raw["choices"]:
            for call in choice["delta"].get("tool_calls", []):
                i = call["index"]
                buffers[i] = buffers.get(i, "") + call["function"]["arguments"]
                try:
                    json.loads(buffers[i])
                except json.JSONDecodeError:
                    continue
                closed.setdefault(i, record.t_ns)
    assert closed == {1: 30, 0: 40}


def test_text_and_absent_usage():
    chunks = [chunk({"content": "Good "}), chunk({"content": "morning"}, "stop")]
    result = receive(chunks)
    assert result.text == "Good morning"
    assert result.finish_reason == "stop"
    assert [record.t_ns for record in result.chunks] == [10, 20]
    assert [record.raw for record in result.chunks] == chunks
    assert result.tool_calls == []
    assert result.usage is None


@pytest.mark.parametrize("error", [None, ConnectionError("stream dropped")])
def test_incomplete_turn_retains_partial_records(error):
    chunks = [
        chunk({"role": "assistant"}),
        chunk({"tool_calls": [fragment(0, "get_order", '{"id":', "a")]}),
        chunk({"tool_calls": [fragment(1, "search", '{"q":"tea"}', "b")]}),
    ]
    with pytest.raises(StreamFailure) as failure:
        receive(chunks, error)
    assert [record.raw for record in failure.value.chunks] == chunks
    assert [record.t_ns for record in failure.value.chunks] == [10, 20, 30]


def test_malformed_final_arguments_retain_evidence():
    chunks = [chunk({"tool_calls": [fragment(0, "search", '{"q":', "b")]}), chunk({}, "tool_calls")]
    with pytest.raises(StreamFailure) as failure:
        receive(chunks)
    assert [record.raw for record in failure.value.chunks] == chunks


class FakeStream:
    """Stands in for the SDK's AsyncStream: async context manager + async iterator."""

    def __init__(self, chunks, error=None):
        self.chunks, self.error, self.closed = chunks, error, False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        self.closed = True

    async def __aiter__(self):
        for item in self.chunks:
            yield item
        if self.error:
            raise self.error


def fake_client(stream):
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        return stream

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def call_stream_chat(client):
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    return (
        asyncio.run(stream_chat(client, "m", messages, tools, 0, temperature=0.0, seed=7)),
        messages,
        tools,
    )


def test_stream_chat_sends_decoding_controls_and_closes_stream():
    stream = FakeStream([chunk({"content": "ok"}, "stop")])
    client, calls = fake_client(stream)
    result, messages, tools = call_stream_chat(client)
    assert calls == [
        {
            "model": "m",
            "messages": messages,
            "tools": tools,
            "temperature": 0.0,
            "seed": 7,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ]
    assert result.text == "ok"
    assert stream.closed


def test_stream_chat_closes_stream_on_failure():
    stream = FakeStream([chunk({"content": "o"})], ConnectionError("dropped"))
    client, _ = fake_client(stream)
    with pytest.raises(StreamFailure) as failure:
        call_stream_chat(client)
    assert len(failure.value.chunks) == 1
    assert stream.closed
