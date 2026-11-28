"""Recorder/Player protocol (the companion library will implement it).

phases.md step 1.9, ADR 0006 (cassette format and canonical request body).

Matching is **strict**: a live request matches a recorded one only if their canonical
bodies are byte-identical. Any change to the context (system prompt, a tool schema, a
history message, a sampling parameter) changes the body, so replay fails loudly instead
of serving a response that no longer belongs to the request. Phase 4 relies on this to
verify losslessness.

Canonical body (ADR 0006):

    json.dumps({model, messages, tools, temperature, seed, stream, stream_options},
               sort_keys=True, separators=(",", ":"))

Absent keys: a key that the caller did not pass (or passed as the SDK's `NOT_GIVEN`
sentinel) is **omitted** from the body. It is not written as `null`, because the SDK
sends nothing for an omitted key but sends `null` for an explicit `None`; the two are
different requests and must stay distinguishable.

Unknown keys: any other request keyword (for example `max_tokens` or `extra_body`)
raises `ValueError`. The `specrt-cassette/1` format cannot represent it, and silently
dropping it would let two different requests match. Supporting more keys needs a new
cassette format version (ADR 0006, Consequences).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from openai import NotGiven

from specrt.llm.chunklog import ChunkRecord
from specrt.types import ToolResult

CASSETTE_FORMAT = "specrt-cassette/1"

# The request keys that make up the canonical body, in the order ADR 0006 lists them.
CANONICAL_KEYS: tuple[str, ...] = (
    "model",
    "messages",
    "tools",
    "temperature",
    "seed",
    "stream",
    "stream_options",
)


def canonical_json(obj: Any) -> str:
    """The one JSON encoding used for matching: sorted keys, no whitespace."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def canonical_request(kwargs: Mapping[str, Any]) -> str:
    """Canonical body of a `chat.completions.create(**kwargs)` call (see module doc)."""
    unknown = sorted(key for key in kwargs if key not in CANONICAL_KEYS)
    if unknown:
        raise ValueError(
            f"Request keys {unknown} are not part of the {CASSETTE_FORMAT} canonical body; "
            "recording them would need a new cassette format version"
        )
    body = {
        key: kwargs[key]
        for key in CANONICAL_KEYS
        if key in kwargs and not isinstance(kwargs[key], NotGiven)
    }
    return canonical_json(body)


def _first_difference_path(recorded: Any, live: Any, path: str = "$") -> str | None:
    """JSON path of the first structural difference, or None if equal."""
    if type(recorded) is not type(live):
        return f"{path} (type {type(recorded).__name__} != {type(live).__name__})"
    if isinstance(recorded, dict):
        for key in sorted(recorded.keys() | live.keys()):
            if key not in live:
                return f"{path}.{key} (missing in live request)"
            if key not in recorded:
                return f"{path}.{key} (not in recorded request)"
            found = _first_difference_path(recorded[key], live[key], f"{path}.{key}")
            if found is not None:
                return found
        return None
    if isinstance(recorded, list):
        for index, (a, b) in enumerate(zip(recorded, live, strict=False)):
            found = _first_difference_path(a, b, f"{path}[{index}]")
            if found is not None:
                return found
        if len(recorded) != len(live):
            return f"{path} (length {len(recorded)} != {len(live)})"
        return None
    return None if recorded == live else path


def describe_difference(recorded: str, live: str, context: int = 40) -> str:
    """Human-readable first difference between two canonical bodies."""
    position = next(
        (i for i, (a, b) in enumerate(zip(recorded, live, strict=False)) if a != b),
        min(len(recorded), len(live)),
    )
    start = max(0, position - context)
    try:
        path = _first_difference_path(json.loads(recorded), json.loads(live))
    except ValueError:
        path = None
    return (
        f"first difference at {path or 'unknown path'}, character {position}:\n"
        f"  recorded: ...{recorded[start : position + context]!r}...\n"
        f"  live:     ...{live[start : position + context]!r}..."
    )


class ReplayMismatch(Exception):
    """The live episode diverged from the cassette.

    Raised for a request whose canonical body differs from the recorded one, a request
    beyond the end of the cassette, a tool result that differs from the recorded one,
    and unconsumed interactions at the end of the episode.
    """


@dataclass(frozen=True)
class RecordedError:
    """A failure seen while recording, so replay can reproduce the same control flow.

    stage: "create" (the request was rejected before any chunk, e.g. an APIError) or
    "stream" (the stream raised after zero or more chunks).
    """

    stage: str
    type: str
    message: str


class Recorder(Protocol):
    """Receives one episode's traffic, in the order it happened."""

    def record_llm(
        self,
        request: Mapping[str, Any],
        chunks: Sequence[ChunkRecord],
        error: RecordedError | None = None,
    ) -> None:
        """One LLM call: its request kwargs (or canonical body) and every received chunk.

        `error` is set when the call failed; `chunks` then holds the partial stream.
        """
        ...

    def record_tool(self, name: str, args: str, result: ToolResult) -> None:
        """One executed tool call: name, raw argument string, and its result."""
        ...


@dataclass(frozen=True)
class PlayedResponse:
    """What the player serves for one matched request."""

    chunks: Sequence[Mapping[str, Any]]  # raw chunk dicts, as recorded
    error: RecordedError | None = None


class Player(Protocol):
    """Serves a recording back, matching requests strictly on the canonical body."""

    def play_llm(self, request: Mapping[str, Any]) -> PlayedResponse:
        """The recorded response for the next request. Raises ReplayMismatch if the
        canonical body differs from the next recorded one, or the recording is used up."""
        ...

    def check_tool(self, name: str, args: str, result: ToolResult) -> None:
        """Compare a live tool result with the next recorded one. Raises ReplayMismatch."""
        ...

    def assert_exhausted(self) -> None:
        """Raise ReplayMismatch if any recorded interaction was not consumed."""
        ...
