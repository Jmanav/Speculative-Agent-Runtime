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

Telemetry (step 1.6): pass `episode=` (an EpisodeTrace) and `registry=` to record the
span tree of phases.md §1.6 under the episode root:

    agent.turn
      agent.context_build   turn start -> request about to be sent
      chat {model}          request sent -> stream closed (CLIENT)
        llm.ttft            request sent -> first content/tool-call chunk
        llm.decode          first such chunk -> last chunk
      execute_tool {tool}   one per call, executor invoked -> returned or raised
      agent.append          history appended -> turn end

Spans are only buffered in memory here; the runner emits them after the episode, so
the loop still does no file I/O. Span times come from the same `clock_ns` readings as
the TurnRecord: turn start = start_s, chat end = llm_end_s, turn end = end_s. For the
ttft/decode split to be meaningful, `clock_ns` must be `perf_counter_ns` (the clock
the streaming client stamps chunks with); chunk times are clamped into the chat span.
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
from specrt.telemetry import semconv as sc
from specrt.telemetry.tracing import (
    EpisodeTrace,
    PendingSpan,
    add_append_span,
    add_chat_span,
    add_context_build_span,
    add_tool_span,
)
from specrt.tools.registry import ToolExecutor, ToolRegistry
from specrt.types import ToolCall, ToolResult, TurnRecord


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


class _TurnSpans:
    """Records the episode's §1.6 spans. Every method is a no-op without a recording
    trace, so the loop below reads the same with telemetry on or off."""

    def __init__(
        self, episode: EpisodeTrace | None, registry: ToolRegistry | None, config: LoopConfig
    ) -> None:
        self._episode = episode if episode is not None and episode.recording else None
        if self._episode is not None and registry is None:
            raise ValueError("registry is required when recording spans")
        self._registry = registry
        self._config = config
        self._turn: PendingSpan | None = None

    def begin(self, turn_index: int, start_ns: int) -> None:
        self._turn = None
        if self._episode is not None:
            self._turn = self._episode.span(
                sc.SPAN_TURN, start_ns, attributes={sc.TURN_INDEX: turn_index}
            )

    def context_build(
        self,
        start_ns: int,
        end_ns: int,
        messages: Sequence[ChatCompletionMessageParam],
        tools: Sequence[ChatCompletionToolParam],
    ) -> None:
        if self._episode is not None and self._turn is not None:
            add_context_build_span(
                self._episode,
                self._turn,
                start_ns=start_ns,
                end_ns=end_ns,
                messages=messages,
                tools=tools,
            )

    def chat(
        self,
        request_ns: int,
        end_ns: int,
        chunks: Sequence[ChunkRecord],
        result: StreamResult | None,
        error: BaseException | None = None,
    ) -> None:
        if self._episode is None or self._turn is None:
            return
        add_chat_span(
            self._episode,
            self._turn,
            model=self._config.model,
            temperature=self._config.temperature,
            request_ns=request_ns,
            end_ns=max(end_ns, request_ns),
            chunks=chunks,
            finish_reason=None if result is None else result.finish_reason,
            usage=None if result is None else result.usage,
            error=None if error is None else f"{type(error).__name__}: {error}",
        )
        if result is not None:
            self._turn.set_attributes(
                {sc.N_TOOL_CALLS: len(result.tool_calls), sc.IS_FINAL: not result.tool_calls}
            )

    def tool(
        self,
        call: ToolCall,
        start_ns: int,
        end_ns: int,
        result: ToolResult | None,
        exception: BaseException | None = None,
    ) -> None:
        if self._episode is None or self._turn is None or self._registry is None:
            return
        spec = self._registry.get(call.name)
        add_tool_span(
            self._episode,
            self._turn,
            call,
            start_ns=start_ns,
            end_ns=max(end_ns, start_ns),
            annotations=None if spec is None else spec.annotations,
            result=result,
            exception=exception,
        )

    def end(self, append_start_ns: int, end_ns: int, n_results: int) -> None:
        if self._episode is None or self._turn is None:
            return
        add_append_span(
            self._episode, self._turn, start_ns=append_start_ns, end_ns=end_ns, n_results=n_results
        )
        self._turn.end(end_ns)

    def abort(self, exc: BaseException, end_ns: int) -> None:
        if self._turn is not None and not self._turn.ended:
            self._turn.fail(f"{type(exc).__name__}: {exc}")
            self._turn.end(max(end_ns, self._turn.start_ns))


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
    episode: EpisodeTrace | None = None,
    registry: ToolRegistry | None = None,
) -> EpisodeRun:
    """Run one episode. Times in TurnRecord are seconds since `episode_origin_ns`.

    `episode`: record spans into this trace; its `origin_ns` must equal
    `episode_origin_ns`. `registry`: the executor's registry, required with a recording
    `episode`, for the tools' read-only and side-effecting annotations.
    """
    if episode is not None and episode.origin_ns != episode_origin_ns:
        raise ValueError("episode.origin_ns must equal episode_origin_ns")
    spans = _TurnSpans(episode, registry, config)

    def since_origin(t_ns: int) -> float:
        return (t_ns - episode_origin_ns) / 1e9

    run = EpisodeRun()
    history: list[ChatCompletionMessageParam] = [{"role": "user", "content": user_prompt}]
    call_ordinal = 0  # position among all model-emitted calls; keys injected latency

    for turn_index in range(config.max_turns):
        start_ns = clock_ns()
        spans.begin(turn_index, start_ns)
        try:
            messages = [_system_message(system_prompt, config, wall_clock), *history]
            request_ns = clock_ns()
            spans.context_build(start_ns, request_ns, messages, tools)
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
                spans.chat(request_ns, clock_ns(), failure.chunks, None, failure)
                run.chunks.append(failure.chunks)
                run.messages = messages
                raise EpisodeFailure(f"turn {turn_index}: {failure}", run) from failure
            except APIError as error:
                # Rejected before any chunk arrived (for example, context too long).
                spans.chat(request_ns, clock_ns(), [], None, error)
                run.chunks.append([])
                run.messages = messages
                raise EpisodeFailure(f"turn {turn_index}: request failed: {error}", run) from error
            llm_end_ns = clock_ns()
            run.chunks.append(result.chunks)
            spans.chat(request_ns, llm_end_ns, result.chunks, result)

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
                tool_start_ns = clock_ns()
                try:
                    tool_result = await executor.execute(call, call_ordinal)
                except BaseException as exc:
                    spans.tool(call, tool_start_ns, clock_ns(), None, exc)
                    raise
                spans.tool(call, tool_start_ns, clock_ns(), tool_result)
                turn.tool_results.append(tool_result)
                call_ordinal += 1

            append_start_ns = clock_ns()
            history.append(_assistant_message(result))
            history.extend(_tool_message(r) for r in turn.tool_results)
            end_ns = clock_ns()
            turn.end_s = since_origin(end_ns)
            spans.end(append_start_ns, end_ns, len(turn.tool_results))
        except BaseException as exc:
            spans.abort(exc, clock_ns())
            raise
        run.turns.append(turn)
        run.messages = [messages[0], *history]

        if turn.is_final:
            run.final_text = result.text
            run.stop_reason = StopReason.FINAL
            return run

    run.stop_reason = StopReason.MAX_TURNS
    return run
