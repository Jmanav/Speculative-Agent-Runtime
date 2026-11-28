"""Baseline serial agent loop.

phases.md step 1.5. Each turn:
1. Build the messages: system prompt, then the history. Tool schemas go in `tools=`.
2. Stream one LLM call and wait for the stream to end.
3. Run each tool call one at a time, in index order.
4. Append the assistant message, then the tool results in index order.
5. Repeat until the model answers without tool calls, or `max_turns` is reached.

This is the reference that every mechanism is measured against, so it is naive on
purpose: no eager dispatch, no concurrency, no context-layout tricks. It also does no
file I/O. Chunks are returned per turn and the caller persists them after the episode,
so logging never sits on the timed path. An episode killed midway loses its chunks,
which is fine because analysis ignores incomplete episodes.

History fidelity: the assistant message echoes the model's text and the tool-call
argument strings verbatim, never re-serialized. Re-encoding could change bytes and
silently break prefix-cache reuse, which Phase 3 measures.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from time import perf_counter_ns

from openai import APIError, AsyncOpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionToolParam,
)
from openai.types.completion_usage import CompletionUsage

from specrt.config import SpecrtSettings
from specrt.llm.chunklog import ChunkRecord
from specrt.llm.client import StreamFailure, StreamResult, stream_chat
from specrt.tools.registry import ToolExecutor
from specrt.types import ToolResult, TurnRecord


@dataclass(frozen=True)
class LoopConfig:
    model: str
    temperature: float = 0.0
    seed: int = 42
    max_turns: int = 15
    # Phase 3 arm: put a timestamp in the system prompt, which changes every turn.
    realistic_volatile_header: bool = False

    @classmethod
    def from_settings(cls, settings: SpecrtSettings) -> LoopConfig:
        return cls(
            model=settings.model,
            temperature=settings.temperature,
            seed=settings.seed,
            max_turns=settings.max_turns,
            realistic_volatile_header=settings.realistic_volatile_header,
        )


class StopReason(StrEnum):
    FINAL = "final"  # the model answered without tool calls
    MAX_TURNS = "max_turns"  # the turn budget ran out


@dataclass
class EpisodeRun:
    """Everything one episode produced, in memory."""

    turns: list[TurnRecord] = field(default_factory=list)
    # Full conversation: system (as sent on the last turn), user, assistant, tool...
    messages: list[ChatCompletionMessageParam] = field(default_factory=list)
    # chunks[i] holds turn i's raw chunks, including a failed turn's partial chunks.
    chunks: list[list[ChunkRecord]] = field(default_factory=list)
    final_text: str | None = None
    stop_reason: StopReason | None = None


class EpisodeFailure(Exception):
    """The LLM stream failed. `run` keeps the completed turns and the partial chunks."""

    def __init__(self, message: str, run: EpisodeRun) -> None:
        super().__init__(message)
        self.run = run


def _system_message(
    prompt: str, config: LoopConfig, wall_clock: Callable[[], datetime]
) -> ChatCompletionMessageParam:
    if config.realistic_volatile_header:
        now = wall_clock().isoformat(timespec="seconds")
        prompt = f"{prompt}\n\nCurrent date and time: {now}"
    return {"role": "system", "content": prompt}


def _assistant_message(result: StreamResult) -> ChatCompletionAssistantMessageParam:
    message: ChatCompletionAssistantMessageParam = {
        "role": "assistant",
        "content": result.text or None,
    }
    if result.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in result.tool_calls
        ]
    return message


def _tool_message(result: ToolResult) -> ChatCompletionToolMessageParam:
    return {"role": "tool", "tool_call_id": result.call_id, "content": json.dumps(result.content)}


def _tokens(usage: CompletionUsage | None) -> tuple[int | None, int | None, int | None]:
    if usage is None:
        return None, None, None
    details = usage.prompt_tokens_details
    cached = details.cached_tokens if details is not None else None
    return usage.prompt_tokens, usage.completion_tokens, cached


async def run_serial_episode(
    client: AsyncOpenAI,
    config: LoopConfig,
    *,
    system_prompt: str,
    user_prompt: str,
    tools: Sequence[ChatCompletionToolParam],
    executor: ToolExecutor,
    episode_origin_ns: int,
    clock_ns: Callable[[], int] = perf_counter_ns,
    wall_clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> EpisodeRun:
    """Run one episode. Times in TurnRecord are seconds since `episode_origin_ns`."""

    def since_origin(t_ns: int) -> float:
        return (t_ns - episode_origin_ns) / 1e9

    run = EpisodeRun()
    history: list[ChatCompletionMessageParam] = [{"role": "user", "content": user_prompt}]
    call_ordinal = 0  # position among all model-emitted calls; keys injected latency

    for turn_index in range(config.max_turns):
        start_ns = clock_ns()
        messages = [_system_message(system_prompt, config, wall_clock), *history]
        try:
            result = await stream_chat(
                client,
                config.model,
                messages,
                tools,
                episode_origin_ns,
                temperature=config.temperature,
                seed=config.seed,
            )
        except StreamFailure as failure:
            run.chunks.append(failure.chunks)
            run.messages = messages
            raise EpisodeFailure(f"turn {turn_index}: {failure}", run) from failure
        except APIError as error:
            # Rejected before any chunk arrived (for example, context too long).
            run.chunks.append([])
            run.messages = messages
            raise EpisodeFailure(f"turn {turn_index}: request failed: {error}", run) from error
        llm_end_ns = clock_ns()
        run.chunks.append(result.chunks)

        input_tokens, output_tokens, cached_tokens = _tokens(result.usage)
        turn = TurnRecord(
            index=turn_index,
            tool_calls=list(result.tool_calls),
            is_final=not result.tool_calls,
            start_s=since_origin(start_ns),
            llm_end_s=since_origin(llm_end_ns),
            finish_reason=result.finish_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
        )

        # collect_stream returns calls sorted by index; run them strictly one by one.
        for call in result.tool_calls:
            turn.tool_results.append(await executor.execute(call, call_ordinal))
            call_ordinal += 1

        history.append(_assistant_message(result))
        history.extend(_tool_message(r) for r in turn.tool_results)
        turn.end_s = since_origin(clock_ns())
        run.turns.append(turn)
        run.messages = [messages[0], *history]

        if turn.is_final:
            run.final_text = result.text
            run.stop_reason = StopReason.FINAL
            return run

    run.stop_reason = StopReason.MAX_TURNS
    return run
