"""
Tool specs, MCP-style annotations, the registry, and the latency-injecting executor.

phases.md step 1.4.

Execution order inside `ToolExecutor.execute`:
1. Look up the tool and validate its arguments. These fail fast, with no injected
   latency, as a client-side check would before calling a real API.
2. Sleep for the injected latency.
3. Run the tool function, which only touches in-memory state and never awaits.

Sleeping *before* the function runs means a call cancelled during its latency
(a speculative miss in Phase 4, a timeout) has no side effect. The state change is
atomic with respect to the event loop.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterable, Iterator
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any

from openai.types.chat import ChatCompletionToolParam
from pydantic import BaseModel, ValidationError

from specrt.tools.latency import LatencyPlan, LatencyProfile
from specrt.types import ToolCall, ToolDispatch, ToolOutcome, ToolResult

# (episode state, validated args model) -> JSON-serializable result
ToolFn = Callable[[Any, Any], Awaitable[Any]]
SleepFn = Callable[[float], Awaitable[None]]


@dataclass(frozen=True)
class ToolAnnotations:
    """
    MCP tool annotation hints. The defaults are MCP's, which assume the worst case.
    destructive and idempotent are only meaningful when read_only is False.
    """

    read_only: bool = False
    destructive: bool = True
    idempotent: bool = False
    open_world: bool = True

    @property
    def side_effecting(self) -> bool:
        return not self.read_only


class ToolError(Exception):
    """A domain failure that is reported back to the model, such as an unknown order ID.

    Any other exception from a tool is a bug in the tool. It propagates, the episode
    gets no summary line, and so the episode is not counted.
    """


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: ToolFn
    annotations: ToolAnnotations
    latency: LatencyProfile
    # Later phases add: speculation policy, argument normalizer, timeout.

    def openai_schema(self) -> ChatCompletionToolParam:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


class ToolRegistry:
    """Ordered set of tool specs. Order is preserved so the `tools=` payload is stable."""

    def __init__(self, specs: Iterable[ToolSpec]) -> None:
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs:
            if spec.name in self._specs:
                raise ValueError(f"Duplicate tool name: {spec.name}")
            self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def __iter__(self) -> Iterator[ToolSpec]:
        return iter(self._specs.values())

    def __len__(self) -> int:
        return len(self._specs)

    def openai_tools(self) -> list[ChatCompletionToolParam]:
        return [spec.openai_schema() for spec in self]


class ToolExecutor:
    """Runs one episode's tool calls against that episode's own state."""

    def __init__(
        self,
        registry: ToolRegistry,
        state: Any,
        latency: LatencyPlan,
        *,
        sleep: SleepFn = asyncio.sleep,
        clock_ns: Callable[[], int] = perf_counter_ns,
    ) -> None:
        self._registry = registry
        self._state = state
        self._latency = latency
        self._sleep = sleep
        self._clock_ns = clock_ns

    async def execute(
        self,
        call: ToolCall,
        call_ordinal: int,
        dispatch: ToolDispatch = ToolDispatch.POST_STREAM,
    ) -> ToolResult:
        """Run one call. `call_ordinal` is its 0-based position among the episode's
        model-emitted calls (turn order, then index order), which keys its latency."""
        start_ns = self._clock_ns()

        def result(content: Any, outcome: ToolOutcome, injected_s: float) -> ToolResult:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                content=content,
                outcome=outcome,
                dispatch=dispatch,
                duration_s=(self._clock_ns() - start_ns) / 1e9,
                injected_latency_s=injected_s,
            )

        spec = self._registry.get(call.name)
        if spec is None:
            return result({"error": f"Unknown tool: {call.name}"}, ToolOutcome.ERROR, 0.0)
        try:
            args = spec.args_model.model_validate_json(call.arguments)
        except ValidationError as exc:
            details = json.loads(exc.json(include_url=False))
            return result(
                {"error": "Invalid arguments", "details": details}, ToolOutcome.ERROR, 0.0
            )

        injected_s = self._latency.sample_s(spec.name, call_ordinal, spec.latency)
        await self._sleep(injected_s)
        try:
            content = await spec.fn(self._state, args)
        except ToolError as exc:
            return result({"error": str(exc)}, ToolOutcome.ERROR, injected_s)
        return result(content, ToolOutcome.OK, injected_s)
