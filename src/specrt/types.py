"""Core records: ToolCall, ToolResult, TurnRecord, EpisodeRecord.

These are the data containers that flow through the whole system.
Every span, every chunk log entry, and every analysis script works with these types.

We use dataclasses (not Pydantic) because these are *internal* records that we
create ourselves — no untrusted input to validate. Pydantic is used for *external*
data (tool arguments from the model, config from env vars).

phases.md step 1.1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ToolDispatch(StrEnum):
    """How was the tool dispatched?

    - post_stream: after the full LLM response finished (Phase 1 baseline)
    - eager: mid-stream, as soon as arguments closed (Phase 2 mechanism A)
    - speculative: predicted before the model even asked for it (Phase 4 mechanism B)
    """

    POST_STREAM = "post_stream"
    EAGER = "eager"
    SPECULATIVE = "speculative"


class ToolOutcome(StrEnum):
    """What happened when we ran the tool?

    - ok: returned a result successfully
    - error: the tool raised an exception
    - timeout: hit the per-tool time limit
    - cancelled: killed (e.g. speculative miss, or another tool failed first)
    """

    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


@dataclass(frozen=True)  # frozen = True means instances are immutable
class ToolCall:
    """One tool call from the model's response.

    frozen=True means instances are immutable — once created, fields can't change.
    This prevents accidental mutation and lets them be used as dict keys / set members.
    """

    # Unique ID assigned by the model for this call (e.g. "call_abc123")
    id: str
    # Which tool to call (e.g. "get_customer")
    name: str
    # The raw JSON string of arguments (e.g. '{"email": "alice@example.com"}')
    arguments: str
    # Position in the model's response (0 = first call, 1 = second, etc.)
    index: int


@dataclass(frozen=True)
class ToolResult:
    """The result of executing one tool call."""

    # Matches the ToolCall.id this result is for
    call_id: str

    # Tool name (copied from the ToolCall for convenience)
    name: str

    # The result data (JSON-serializable — will be sent back to the model)
    content: Any

    # What happened (ok, error, timeout, cancelled)
    outcome: ToolOutcome

    # How was this tool dispatched (post_stream, eager, speculative)
    dispatch: ToolDispatch

    # Wall-clock duration in seconds (for analysis)
    duration_s: float

    # Injected mock latency in seconds (span attribute specrt.tool.injected_latency_s)
    injected_latency_s: float = 0.0

    # Was this a speculative execution? (always False in Phase 1)
    speculative: bool = False


@dataclass
class TurnRecord:
    """One turn = one LLM call + its tool executions.

    A turn starts when we send messages to the model and ends when all tool
    results are appended to the history (or the model gives a final answer).
    """

    # Turn number within the episode (0-indexed)
    index: int
    # The tool calls the model made this turn (empty if final answer)
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Results from executing those tool calls
    tool_results: list[ToolResult] = field(default_factory=list)
    # Is this the last turn? (model gave a final text answer, no tool calls)
    is_final: bool = False

    # --- Timing (seconds since episode start) ---
    # When we started building the context / message list
    start_s: float = 0.0

    # When the LLM response stream finished
    llm_end_s: float = 0.0

    # When all tools finished and results were appended
    end_s: float = 0.0

    # Why the LLM stream ended ("tool_calls", "stop", "length", ...)
    finish_reason: str = ""

    # --- Token counts (from the model's usage response) ---
    # None means the server did not report the value, which is different from 0.
    input_tokens: int | None = None
    output_tokens: int | None = None

    # Tokens that hit the prefix cache (skipped prefill). None unless vLLM runs with
    # --enable-prompt-tokens-details.
    cached_tokens: int | None = None


@dataclass
class EpisodeRecord:
    """One episode = one complete task attempt.

    This is the unit of resumability: if a job dies mid-episode, the episode is
    discarded and re-run. If it completes, a summary line is written to
    episodes.jsonl and analysis counts it.
    """

    # Unique key for this episode — hash of (arm, task, repeat, git SHA)
    key: str
    # Which benchmark arm (e.g. "serial", "+A+D", "lg_default")
    arm: str
    # Which workload (e.g. "shopdesk", "tau2_airline")
    workload: str
    # Task identifier within the workload
    task_id: str
    # Repeat number (0, 1, 2 for r=3 repeats)
    repeat: int
    # Random seed for this episode (controls tool latency injection)
    seed: int
    # Git SHA of the src/ directory (for reproducibility)
    git_sha: str
    # Model name used (e.g. "Qwen/Qwen3-4B")
    model: str

    # --- Results (filled after the episode completes) ---
    turns: list[TurnRecord] = field(default_factory=list)
    # Did the task succeed? (checked by the task's success checker)
    success: bool | None = None
    # Total number of turns taken
    n_turns: int = 0
    # Total number of tool calls across all turns
    n_tool_calls: int = 0
    # End-to-end time in seconds
    e2e_s: float = 0.0
    # Is this a warmup episode? (excluded from analysis)
    warmup: bool = False
