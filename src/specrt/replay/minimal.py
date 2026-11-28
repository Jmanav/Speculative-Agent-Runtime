"""Minimal cassette recorder and player, used until the companion library is ready.

phases.md step 1.9. One cassette file per episode, in the ADR 0006 format
(`specrt-cassette/1`):

    {"format": "specrt-cassette/1", "episode_key": "...",
     "meta": {"model", "revision", "dtype", "gpu", "vllm_version", "parser",
              "recorded_unix_ns", "synthetic", "workload", "task_id", "data_seed"},
     "llm": [{"request": {...canonical body...}, "chunks": [{"t_ns", "raw"}]}],
     "tools": [{"name", "arguments", "outcome", "content"}],
     "expected": {"final_text", "span_shape"}}

`workload`, `task_id` and `data_seed` are optional additions to the ADR's `meta`: replay
re-runs the tools for real against a fresh `generate_shop(data_seed)` state and runs the
task's success checker, so it must know which task and seed it is replaying. An
interaction whose call failed while recording also carries an optional `"error"` object
(`RecordedError`); successful interactions have exactly the ADR keys.

A cassette is valid only for the model revision, dtype, GPU and vLLM version in `meta`
(phase log: dev runs on the T4 are fp16, the benchmark GPU runs bf16).

Recording:
- `RecordingClient` wraps an AsyncOpenAI-like client and is a drop-in for `stream_chat`.
- `RecordingExecutor` is a `ToolExecutor` that also records each executed call.
- `CassetteRecorder` collects both and builds the `Cassette`.

Replay:
- `CassettePlayer` serves interactions in order with strict canonical matching.
- `ReplayClient` is the AsyncOpenAI-like front end that `run_serial_episode` calls.
- `VerifyingExecutor` re-executes tools for real (they are deterministic against fresh
  state) and checks every result against the recorded one.
Timing is not reproduced: replayed chunks arrive with no delay (phases.md: timing is
not compared under replay).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace, TracebackType
from typing import Any, Self

import httpx
from openai import APIError
from openai.types.chat import ChatCompletionChunk

from specrt.llm.chunklog import ChunkRecord
from specrt.replay.interface import (
    CASSETTE_FORMAT,
    PlayedResponse,
    RecordedError,
    Recorder,
    ReplayMismatch,
    canonical_json,
    canonical_request,
    describe_difference,
)
from specrt.tools.latency import LatencyPlan
from specrt.tools.registry import SleepFn, ToolExecutor, ToolRegistry
from specrt.types import ToolCall, ToolDispatch, ToolResult

# --- Cassette data -----------------------------------------------------------------


@dataclass
class CassetteMeta:
    """What the cassette is valid for. None means unknown (e.g. a synthetic recording)."""

    model: str
    revision: str | None = None
    dtype: str | None = None
    gpu: str | None = None
    vllm_version: str | None = None
    parser: str | None = None
    recorded_unix_ns: int = field(default_factory=time.time_ns)
    synthetic: bool = False
    # Optional additions to ADR 0006 meta (see module docstring).
    workload: str | None = None
    task_id: str | None = None
    data_seed: int | None = None


@dataclass
class LlmInteraction:
    request: dict[str, Any]  # the canonical body, as a JSON object
    chunks: list[dict[str, Any]]  # [{"t_ns": int, "raw": {...}}]
    error: RecordedError | None = None

    @property
    def canonical(self) -> str:
        return canonical_json(self.request)


@dataclass
class ToolInteraction:
    name: str
    arguments: str  # the raw JSON argument string the model emitted
    outcome: str
    content: Any


@dataclass
class Expected:
    """Filled by the runner after the episode; compared by the replay CI test."""

    final_text: str | None = None
    span_shape: list[str] | None = None


@dataclass
class Cassette:
    episode_key: str
    meta: CassetteMeta
    llm: list[LlmInteraction] = field(default_factory=list)
    tools: list[ToolInteraction] = field(default_factory=list)
    expected: Expected = field(default_factory=Expected)
    format: str = CASSETTE_FORMAT

    @property
    def first_request(self) -> dict[str, Any]:
        """The first canonical request body (model, temperature, seed, prompts, tools)."""
        if not self.llm:
            raise ValueError("Cassette has no LLM interactions")
        return self.llm[0].request

    def to_json(self) -> dict[str, Any]:
        llm = []
        for interaction in self.llm:
            item: dict[str, Any] = {"request": interaction.request, "chunks": interaction.chunks}
            if interaction.error is not None:
                item["error"] = {
                    "stage": interaction.error.stage,
                    "type": interaction.error.type,
                    "message": interaction.error.message,
                }
            llm.append(item)
        m = self.meta
        return {
            "format": self.format,
            "episode_key": self.episode_key,
            "meta": {
                "model": m.model,
                "revision": m.revision,
                "dtype": m.dtype,
                "gpu": m.gpu,
                "vllm_version": m.vllm_version,
                "parser": m.parser,
                "recorded_unix_ns": m.recorded_unix_ns,
                "synthetic": m.synthetic,
                "workload": m.workload,
                "task_id": m.task_id,
                "data_seed": m.data_seed,
            },
            "llm": llm,
            "tools": [
                {
                    "name": t.name,
                    "arguments": t.arguments,
                    "outcome": t.outcome,
                    "content": t.content,
                }
                for t in self.tools
            ],
            "expected": {
                "final_text": self.expected.final_text,
                "span_shape": self.expected.span_shape,
            },
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Cassette:
        fmt = data.get("format")
        if fmt != CASSETTE_FORMAT:
            raise ValueError(f"Unsupported cassette format {fmt!r}; expected {CASSETTE_FORMAT!r}")
        try:
            m = data["meta"]
            meta = CassetteMeta(
                model=m["model"],
                revision=m["revision"],
                dtype=m["dtype"],
                gpu=m["gpu"],
                vllm_version=m["vllm_version"],
                parser=m["parser"],
                recorded_unix_ns=m["recorded_unix_ns"],
                synthetic=m["synthetic"],
                workload=m.get("workload"),
                task_id=m.get("task_id"),
                data_seed=m.get("data_seed"),
            )
            llm = [
                LlmInteraction(
                    request=item["request"],
                    chunks=item["chunks"],
                    error=None if item.get("error") is None else RecordedError(**item["error"]),
                )
                for item in data["llm"]
            ]
            tools = [
                ToolInteraction(t["name"], t["arguments"], t["outcome"], t["content"])
                for t in data["tools"]
            ]
            expected = Expected(data["expected"]["final_text"], data["expected"]["span_shape"])
            return cls(data["episode_key"], meta, llm, tools, expected, fmt)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Malformed cassette: {exc!r}") from exc

    def save(self, path: Path) -> None:
        """Write UTF-8 JSON with LF line endings, atomically (a killed job leaves no
        half-written cassette)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_json(), indent=1, ensure_ascii=False) + "\n"
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> Cassette:
        with path.open(encoding="utf-8") as file:
            return cls.from_json(json.load(file))


# --- Recording ---------------------------------------------------------------------


def _snapshot(value: Any) -> Any:
    """A deep, JSON-normalized copy, so later state mutation cannot change the record."""
    return json.loads(json.dumps(value))


class CassetteRecorder:
    """The `Recorder` that builds one episode's `Cassette` in memory."""

    def __init__(self, episode_key: str, meta: CassetteMeta) -> None:
        self.cassette = Cassette(episode_key, meta)

    def record_llm(
        self,
        request: Mapping[str, Any],
        chunks: Sequence[ChunkRecord],
        error: RecordedError | None = None,
    ) -> None:
        self.cassette.llm.append(
            LlmInteraction(
                request=json.loads(canonical_request(request)),
                chunks=[
                    {"t_ns": c.t_ns, "raw": c.raw.model_dump(mode="json", exclude_unset=True)}
                    for c in chunks
                ],
                error=error,
            )
        )

    def record_tool(self, name: str, args: str, result: ToolResult) -> None:
        self.cassette.tools.append(
            ToolInteraction(name, args, str(result.outcome), _snapshot(result.content))
        )

    def finish(self, *, final_text: str | None, span_shape: list[str] | None = None) -> Cassette:
        """Fill the `expected` block and return the cassette (call `save` on it)."""
        self.cassette.expected = Expected(final_text, span_shape)
        return self.cassette


class _RecordingStream:
    """Wraps one SDK stream; hands the chunks to the recorder once the stream ends.

    The interaction is recorded exactly once, at the first of: the iterator finishing,
    the iterator raising (recorded with `error`, stage "stream"), or the context manager
    exiting (covers a consumer that stops early or is cancelled). A stream that is never
    exited nor finished is never recorded; strict replay then reports the extra request.
    """

    def __init__(
        self,
        inner: Any,
        request: dict[str, Any],
        recorder: Recorder,
        episode_origin_ns: int,
        clock_ns: Callable[[], int],
    ) -> None:
        self._inner = inner
        self._iter: Any = None
        self._request = request
        self._recorder = recorder
        self._origin = episode_origin_ns
        self._clock_ns = clock_ns
        self._chunks: list[ChunkRecord] = []
        self._done = False

    def _commit(self, error: BaseException | None) -> None:
        if self._done:
            return
        self._done = True
        recorded = None
        if error is not None:
            recorded = RecordedError("stream", type(error).__name__, str(error))
        self._recorder.record_llm(self._request, self._chunks, recorded)

    async def __aenter__(self) -> Self:
        await self._inner.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        # If the iterator already finished, this is a no-op. Otherwise the consumer left
        # early (or raised, or was cancelled): record the partial stream, with `exc`.
        self._commit(exc)
        result: bool | None = await self._inner.__aexit__(exc_type, exc, tb)
        return result

    def __aiter__(self) -> Self:
        if self._iter is None:
            self._iter = self._inner.__aiter__()
        return self

    async def __anext__(self) -> ChatCompletionChunk:
        if self._iter is None:
            self._iter = self._inner.__aiter__()
        try:
            chunk: ChatCompletionChunk = await self._iter.__anext__()
        except StopAsyncIteration:
            self._commit(None)
            raise
        except Exception as exc:
            self._commit(exc)
            raise
        self._chunks.append(ChunkRecord(self._clock_ns() - self._origin, chunk))
        return chunk


class RecordingClient:
    """Drop-in for an AsyncOpenAI client in `stream_chat`; records every call.

    One instance per episode, because chunk times are relative to that episode's origin.
    Only `chat.completions.create` is intercepted; `close()` is delegated.
    """

    def __init__(
        self,
        client: Any,
        recorder: Recorder,
        episode_origin_ns: int,
        *,
        clock_ns: Callable[[], int] = perf_counter_ns,
    ) -> None:
        self._client = client
        self._recorder = recorder
        self._origin = episode_origin_ns
        self._clock_ns = clock_ns
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> _RecordingStream:
        # Canonicalize (and so snapshot) before the call: the caller may mutate its
        # message list afterwards, and unknown keys must fail before anything is sent.
        request = json.loads(canonical_request(kwargs))
        try:
            inner = await self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            error = RecordedError("create", type(exc).__name__, str(exc))
            self._recorder.record_llm(request, [], error)
            raise
        return _RecordingStream(inner, request, self._recorder, self._origin, self._clock_ns)

    async def close(self) -> None:
        await self._client.close()


class RecordingExecutor(ToolExecutor):
    """A `ToolExecutor` that also records every executed call (registry.py unchanged)."""

    def __init__(
        self,
        registry: ToolRegistry,
        state: Any,
        latency: LatencyPlan,
        recorder: Recorder,
        *,
        sleep: SleepFn = asyncio.sleep,
        clock_ns: Callable[[], int] = perf_counter_ns,
    ) -> None:
        super().__init__(registry, state, latency, sleep=sleep, clock_ns=clock_ns)
        self._recorder = recorder

    async def execute(
        self,
        call: ToolCall,
        call_ordinal: int,
        dispatch: ToolDispatch = ToolDispatch.POST_STREAM,
    ) -> ToolResult:
        result = await super().execute(call, call_ordinal, dispatch)
        self._recorder.record_tool(call.name, call.arguments, result)
        return result


# --- Replay ------------------------------------------------------------------------


class ReplayedStreamError(Exception):
    """Re-raised during replay where the recorded stream raised."""


def _replayed_api_error(error: RecordedError) -> APIError:
    request = httpx.Request("POST", "http://replay.invalid/v1/chat/completions")
    return APIError(f"[replayed {error.type}] {error.message}", request, body=None)


class CassettePlayer:
    """The strict `Player` over one `Cassette`."""

    def __init__(self, cassette: Cassette) -> None:
        self.cassette = cassette
        self.llm_index = 0
        self.tool_index = 0

    def play_llm(self, request: Mapping[str, Any]) -> PlayedResponse:
        live = canonical_request(request)
        index = self.llm_index
        if index >= len(self.cassette.llm):
            raise ReplayMismatch(
                f"LLM request #{index} is beyond the cassette, which has "
                f"{len(self.cassette.llm)} interactions (episode {self.cassette.episode_key})"
            )
        interaction = self.cassette.llm[index]
        recorded = interaction.canonical
        if live != recorded:
            raise ReplayMismatch(
                f"LLM request #{index} does not match the cassette "
                f"(episode {self.cassette.episode_key}); " + describe_difference(recorded, live)
            )
        self.llm_index += 1
        return PlayedResponse([c["raw"] for c in interaction.chunks], interaction.error)

    def check_tool(self, name: str, args: str, result: ToolResult) -> None:
        index = self.tool_index
        if index >= len(self.cassette.tools):
            raise ReplayMismatch(
                f"Tool call #{index} ({name}) is beyond the cassette, which has "
                f"{len(self.cassette.tools)} tool results"
            )
        want = self.cassette.tools[index]
        # Compare content in the exact encoding the loop sends back to the model.
        got = (name, args, str(result.outcome), json.dumps(result.content))
        expected = (want.name, want.arguments, want.outcome, json.dumps(want.content))
        fields = ("name", "arguments", "outcome", "content")
        for field_name, a, b in zip(fields, expected, got, strict=True):
            if a != b:
                raise ReplayMismatch(
                    f"Tool call #{index} {field_name} differs from the cassette: "
                    f"recorded {a!r}, live {b!r}"
                )
        self.tool_index += 1

    def assert_exhausted(self) -> None:
        unused_llm = len(self.cassette.llm) - self.llm_index
        unused_tools = len(self.cassette.tools) - self.tool_index
        if unused_llm or unused_tools:
            raise ReplayMismatch(
                f"Cassette {self.cassette.episode_key} not exhausted: {unused_llm} LLM "
                f"interaction(s) from #{self.llm_index} and {unused_tools} tool result(s) "
                f"from #{self.tool_index} were not consumed"
            )


class _ReplayStream:
    """Async context manager and iterator over replayed chunks, with no delay."""

    def __init__(self, chunks: list[ChatCompletionChunk], error: RecordedError | None) -> None:
        self._chunks = chunks
        self._error = error
        self._position = 0

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> ChatCompletionChunk:
        if self._position < len(self._chunks):
            self._position += 1
            return self._chunks[self._position - 1]
        if self._error is not None:
            raise ReplayedStreamError(f"[replayed {self._error.type}] {self._error.message}")
        raise StopAsyncIteration


class ReplayClient:
    """AsyncOpenAI-like client that serves a cassette; never touches the network."""

    def __init__(self, player: CassettePlayer) -> None:
        self.player = player
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @classmethod
    def from_cassette(cls, cassette: Cassette) -> ReplayClient:
        return cls(CassettePlayer(cassette))

    async def _create(self, **kwargs: Any) -> _ReplayStream:
        played = self.player.play_llm(kwargs)
        if played.error is not None and played.error.stage == "create":
            raise _replayed_api_error(played.error)
        chunks = [ChatCompletionChunk.model_validate(raw) for raw in played.chunks]
        return _ReplayStream(chunks, played.error)

    def assert_exhausted(self) -> None:
        self.player.assert_exhausted()

    async def close(self) -> None:
        return None


class VerifyingExecutor(ToolExecutor):
    """Runs tools for real and checks each result strictly against the cassette."""

    def __init__(
        self,
        registry: ToolRegistry,
        state: Any,
        latency: LatencyPlan,
        player: CassettePlayer,
        *,
        sleep: SleepFn = asyncio.sleep,
        clock_ns: Callable[[], int] = perf_counter_ns,
    ) -> None:
        super().__init__(registry, state, latency, sleep=sleep, clock_ns=clock_ns)
        self._player = player

    async def execute(
        self,
        call: ToolCall,
        call_ordinal: int,
        dispatch: ToolDispatch = ToolDispatch.POST_STREAM,
    ) -> ToolResult:
        result = await super().execute(call, call_ordinal, dispatch)
        self._player.check_tool(call.name, call.arguments, result)
        return result


# --- Span tree shape ---------------------------------------------------------------


def span_shape(span_lines: Iterable[Mapping[str, Any]]) -> list[str]:
    """Deterministic shape of one episode's span tree, from ADR 0006 spans.jsonl lines.

    Pre-order list of "depth:name". Siblings are ordered by `t_start_ns`, then name, so
    the order of the input lines does not matter. No timing value appears in the
    result, so a replayed episode (which runs with different timings) has the same
    shape as its recording. Raises ValueError for lines from several episodes, duplicate
    span IDs, or spans whose parent is missing (orphans or cycles).
    """
    spans = list(span_lines)
    keys = {span.get("episode_key") for span in spans}
    if len(keys) > 1:
        episodes = sorted(map(str, keys))
        raise ValueError(f"span_shape takes one episode's spans, got episodes {episodes}")
    by_id: dict[str, Mapping[str, Any]] = {}
    for span in spans:
        if span["span_id"] in by_id:
            raise ValueError(f"Duplicate span_id {span['span_id']}")
        by_id[span["span_id"]] = span
    children: dict[str | None, list[Mapping[str, Any]]] = {}
    for span in spans:
        parent = span.get("parent_span_id")
        if parent is not None and parent not in by_id:
            raise ValueError(f"Orphan span {span['name']!r}: parent {parent} not found")
        children.setdefault(parent, []).append(span)

    shape: list[str] = []

    def visit(parent: str | None, depth: int) -> None:
        for span in sorted(children.get(parent, []), key=lambda s: (s["t_start_ns"], s["name"])):
            shape.append(f"{depth}:{span['name']}")
            visit(span["span_id"], depth + 1)

    visit(None, 0)
    if len(shape) != len(spans):
        raise ValueError("Span tree has a cycle: some spans are unreachable from a root")
    return shape
