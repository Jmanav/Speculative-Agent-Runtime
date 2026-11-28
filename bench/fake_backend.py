"""Oracle backend: an in-process fake of the AsyncOpenAI streaming client.

FOR TESTS AND OFFLINE DEVELOPMENT ONLY. It is not a benchmark arm and its timings are
not measurements: it never runs a model, it replays each ShopDesk task's reference
solution. Cassettes recorded from it are marked `synthetic: true` by the runner, and
the runner names its model `specrt-oracle` so its spans can never pass for a real run.

What it does, per request:
- Finds the task by the first user message (the task prompt).
- Counts the tool results already in the history. While reference calls remain, it
  emits the next *group* of calls in one assistant message: consecutive reference
  calls to the same tool (for example one `get_shipment` per open order) go out
  together as parallel tool calls with indices 0..k-1, so multi-call turns exist.
  With `group_calls=False` it emits one call per turn.
- Once all reference calls are answered, it streams a final answer that names one
  phrase from every required-fact group, so `check_success` passes for read tasks
  (write tasks pass through the state diff the reference calls produce).

Streams look like vLLM's: a role chunk, the tool name, the argument string split over
several chunks, a finish chunk, then a usage-only chunk (`include_usage`). Optional
deterministic delays (`ttft_ms` before the first chunk, `chunk_delay_ms` between
chunks) make streams take measurable time; on Windows `asyncio.sleep` rounds short
sleeps up to the ~15.6 ms timer tick.

Usage numbers are synthetic (prompt tokens = request characters // 4), and no
`cached_tokens` is reported, because there is no prefix cache to report on.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace, TracebackType
from typing import Any, Self

from openai.types.chat import ChatCompletionChunk

from specrt.tools.domains.shopdesk import Task
from specrt.tools.domains.shopdesk.tasks import ReferenceCall

ORACLE_MODEL = "specrt-oracle"


@dataclass(frozen=True)
class OracleSettings:
    ttft_ms: float = 0.0
    chunk_delay_ms: float = 0.0
    group_calls: bool = True
    # Number of chunks each tool-call argument string is split into.
    argument_chunks: int = 3


def call_groups(calls: Sequence[ReferenceCall], *, group: bool = True) -> list[list[int]]:
    """Reference call indices per assistant turn (see module docstring)."""
    groups: list[list[int]] = []
    for index, call in enumerate(calls):
        if group and groups and calls[groups[-1][-1]].name == call.name:
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def final_answer(task: Task) -> str:
    facts = "; ".join(group[0] for group in task.required_facts)
    return f"All done. {facts}".strip() if facts else "All done. Your request is complete."


def _split(text: str, parts: int) -> list[str]:
    if parts <= 1 or len(text) <= 1:
        return [text]
    size = max(1, -(-len(text) // parts))
    return [text[i : i + size] for i in range(0, len(text), size)]


class _Stream:
    """Async context manager and iterator, like the SDK's AsyncStream."""

    def __init__(self, chunks: list[ChatCompletionChunk], settings: OracleSettings) -> None:
        self._chunks = chunks
        self._settings = settings

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[ChatCompletionChunk]:
        for position, item in enumerate(self._chunks):
            delay_ms = self._settings.ttft_ms if position == 0 else self._settings.chunk_delay_ms
            if delay_ms > 0:
                await asyncio.sleep(delay_ms / 1000.0)
            yield item


class OracleClient:
    """Drop-in for `AsyncOpenAI` in `stream_chat` that solves ShopDesk tasks."""

    def __init__(self, tasks: Iterable[Task], settings: OracleSettings | None = None) -> None:
        self.settings = settings or OracleSettings()
        self._by_prompt = {task.prompt: task for task in tasks}
        self.requests = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _chunk(
        self,
        model: str,
        delta: dict[str, Any] | None = None,
        finish: str | None = None,
        usage: dict[str, int] | None = None,
    ) -> ChatCompletionChunk:
        choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
        return ChatCompletionChunk.model_validate(
            {
                "id": f"oracle-{self.requests}",
                "model": model,
                "created": 0,
                "object": "chat.completion.chunk",
                "choices": choices,
                "usage": usage,
            }
        )

    async def _create(self, **kwargs: Any) -> _Stream:
        self.requests += 1
        model = str(kwargs["model"])
        messages = list(kwargs["messages"])
        prompt = next((m.get("content") for m in messages if m.get("role") == "user"), None)
        task = self._by_prompt.get(str(prompt))
        if task is None:
            raise ValueError(f"oracle backend: no task has the prompt {prompt!r}")
        done = sum(1 for m in messages if m.get("role") == "tool")
        groups = call_groups(task.reference_calls, group=self.settings.group_calls)
        starts = [g[0] for g in groups]

        chunks = [self._chunk(model, {"role": "assistant", "content": ""})]
        n_generated = 0
        if done < len(task.reference_calls):
            if done not in starts:
                raise ValueError(
                    f"oracle backend: {done} tool results is not a turn boundary for "
                    f"{task.task_id}; the history diverged from the reference solution"
                )
            group = groups[starts.index(done)]
            for index, ref in enumerate(task.reference_calls[i] for i in group):
                head = {
                    "index": index,
                    "id": f"call_{done + index}",
                    "type": "function",
                    "function": {"name": ref.name, "arguments": ""},
                }
                chunks.append(self._chunk(model, {"tool_calls": [head]}))
                arguments = json.dumps(ref.arguments)
                for part in _split(arguments, self.settings.argument_chunks):
                    delta = {"index": index, "function": {"arguments": part}}
                    chunks.append(self._chunk(model, {"tool_calls": [delta]}))
                    n_generated += 1
            chunks.append(self._chunk(model, {}, "tool_calls"))
        else:
            for word in _split(final_answer(task), 4):
                chunks.append(self._chunk(model, {"content": word}))
                n_generated += 1
            chunks.append(self._chunk(model, {}, "stop"))
        prompt_chars = len(json.dumps(messages)) + len(json.dumps(kwargs.get("tools") or []))
        usage = {
            "prompt_tokens": max(1, prompt_chars // 4),
            "completion_tokens": n_generated,
            "total_tokens": max(1, prompt_chars // 4) + n_generated,
        }
        chunks.append(self._chunk(model, usage=usage))
        return _Stream(chunks, self.settings)

    async def close(self) -> None:
        return None
