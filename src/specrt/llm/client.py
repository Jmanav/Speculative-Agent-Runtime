"""Step 1.3 streaming client and response contract."""

import json
from collections.abc import AsyncIterable, Callable, Sequence
from dataclasses import dataclass, field
from time import perf_counter_ns

from openai import AsyncOpenAI
from openai.types.chat import (
    ChatCompletionChunk,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)
from openai.types.completion_usage import CompletionUsage

from specrt.llm.chunklog import ChunkRecord
from specrt.types import ToolCall


@dataclass
class _PendingCall:
    id: str = ""
    name: list[str] = field(default_factory=list)
    arguments: list[str] = field(default_factory=list)


@dataclass
class StreamResult:
    text: str
    tool_calls: list[ToolCall]
    finish_reason: str
    usage: CompletionUsage | None
    chunks: list[ChunkRecord]


class StreamFailure(Exception):
    """A failed turn with all chunks received before the failure."""

    def __init__(self, message: str, chunks: list[ChunkRecord]) -> None:
        super().__init__(message)
        self.chunks = chunks


async def collect_stream(
    stream: AsyncIterable[ChatCompletionChunk],
    episode_origin_ns: int,
    clock_ns: Callable[[], int] = perf_counter_ns,
) -> StreamResult:
    """Assemble one assistant turn while preserving its timestamped raw chunks."""
    records: list[ChunkRecord] = []
    fragments: list[str] = []
    pending: dict[int, _PendingCall] = {}
    finish_reason = None
    usage = None
    try:
        async for chunk in stream:
            records.append(ChunkRecord(clock_ns() - episode_origin_ns, chunk))
            if chunk.usage is not None:
                usage = chunk.usage
            for choice in chunk.choices:
                for delta in choice.delta.tool_calls or ():
                    if delta.index not in pending:
                        pending[delta.index] = _PendingCall()
                    call = pending[delta.index]
                    if delta.id:
                        call.id = delta.id
                    if delta.function is not None:
                        call.name.append(delta.function.name or "")
                        call.arguments.append(delta.function.arguments or "")
                if choice.delta.content is not None:
                    fragments.append(choice.delta.content)
                if choice.finish_reason is not None:
                    finish_reason = choice.finish_reason
    except Exception as exc:
        raise StreamFailure(f"Failed while reading stream: {exc}", records) from exc

    if finish_reason is None:
        raise StreamFailure("Stream ended before a finish reason arrived", records)
    tool_calls = []
    for index, call in sorted(pending.items()):
        name = "".join(call.name)
        arguments = "".join(call.arguments)
        if not call.id or not name:
            raise StreamFailure(f"Tool call {index} is missing its ID or name", records)
        try:
            parsed = json.loads(arguments)
        except ValueError as exc:
            raise StreamFailure(f"Tool call {index} has invalid JSON arguments", records) from exc
        if not isinstance(parsed, dict):
            raise StreamFailure(f"Tool call {index} arguments must be a JSON object", records)
        tool_calls.append(ToolCall(id=call.id, name=name, arguments=arguments, index=index))
    return StreamResult("".join(fragments), tool_calls, finish_reason, usage, records)


async def stream_chat(
    client: AsyncOpenAI,
    model: str,
    messages: Sequence[ChatCompletionMessageParam],
    tools: Sequence[ChatCompletionToolParam],
    episode_origin_ns: int,
    *,
    temperature: float,
    seed: int,
) -> StreamResult:
    """Send one streaming chat request and collect it into a StreamResult.

    temperature and seed are required keywords so no caller silently falls back
    to server defaults (design decision 8: greedy decoding with a fixed seed).
    """
    stream = await client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        temperature=temperature,
        seed=seed,
        stream=True,
        stream_options={"include_usage": True},
    )
    async with stream:
        return await collect_stream(stream, episode_origin_ns)
