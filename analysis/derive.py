"""Derived timings: stream events, critical path, GPU idle, per-turn and per-call tables.

phases.md step 1.7. Works offline from the frames of `analysis.load` (spans.jsonl and
chunks.jsonl). All times are integer nanoseconds relative to the episode origin (the
ADR 0006 axis shared by spans and chunks). Nothing here is computed on the timed path.

Stream events (from chunks.jsonl, per episode, turn and tool-call index i)
--------------------------------------------------------------------------
Chunks of a turn are taken in `chunk_index` order. For each chunk and each choice in
`raw["choices"]`, each entry of `delta.tool_calls` contributes to the call with its
`index`:

- `name_seen[i]`: the first chunk whose `function.name` for index i is non-empty.
- `args_closed[i]`: the first chunk k at which `json.loads(A_i(k))` succeeds **and gives a
  JSON object**, where A_i(k) is the concatenation of every non-empty
  `function.arguments` fragment for index i in chunks 0..k. It is only re-tested at
  chunks that add a fragment (A_i does not change otherwise). This is the O(n²) re-parse
  that phases.md allows offline. The "object" condition is stricter than "parses": a
  bare number would "close" early (`1` then `10`), and tool arguments must be an object
  anyway (the streaming client rejects anything else). Whitespace and braces inside
  strings need no special care, because `json.loads` decides.
- `first_token`: the first chunk with a non-empty `delta.content` or a non-empty
  `delta.tool_calls`, the same rule `specrt.telemetry.tracing` uses to end `llm.ttft`.

Each event is reported as its chunk index and its `t_ns`. If no chunk qualifies, both are
missing (NaN). Chunk times are not clamped; span times are (the tracing layer clamps chunk
times into the `chat` span), so they agree except for clock pathologies.

Critical path (from spans.jsonl, per episode)
---------------------------------------------
Window W = [t_start, t_end] of the `agent.episode` root; E2E = t_end - t_start. Let
U_c be the union of the intervals of every span of class c, clipped to W:
U_ttft (`llm.ttft`), U_decode (`llm.decode`), U_tool (`execute_tool *`). Each instant
of W gets exactly one category, by priority:

    llm_ttft         = |U_ttft|
    llm_decode       = |U_decode \\ U_ttft|
    tool             = |U_tool \\ (U_ttft ∪ U_decode)|
    client_overhead  = |W \\ (U_ttft ∪ U_decode ∪ U_tool)|

Implementation: the endpoints of all clipped intervals (and of W) cut W into elementary
segments; each segment lies entirely inside or outside each union, so it takes the
first active category in priority order. Segment lengths are integer ns and partition
W, so the four categories sum to E2E **exactly** (phases.md check 2 asks for 1%).
Overlapped time counts once, under the higher-priority (LLM) category. `speculate`
spans are not tool spans here: a speculative execution is expected to emit its own
`execute_tool` span (Phase 4 decides; revisit then).

GPU idle (per episode)
----------------------
    gpu_idle_ns   = E2E - |U_chat|          (U_chat: union of `chat {model}` spans in W)
    gpu_idle_frac = gpu_idle_ns / E2E       (NaN when E2E = 0)

The chat span runs from request sent to stream closed, so request/stream network time
counts as busy. That is the phases.md definition ("no `chat` span active").

Per-turn table (`turn_table`)
-----------------------------
One row per `agent.turn`: its interval; the context_build, chat, llm.ttft, llm.decode
and append intervals (earliest start, latest end of that span type in the turn);
`n_tool_calls`, `tool_start_ns` (first tool start), `tool_end_ns` (last tool end),
`tool_sum_ns` (Σ durations), `tool_max_ns`; tokens from the chat span attributes
`gen_ai.usage.input_tokens`, `specrt.llm.cached_tokens`, `gen_ai.usage.output_tokens`
(float, NaN when the attribute is absent: "not reported" is not 0); and, from the chunk
events, `first_token_t_ns`, `earliest_name_seen_t_ns`, `earliest_args_closed_t_ns`,
`n_chunks` and `has_chunks`.

Per-call table (`tool_table`)
-----------------------------
One row per `execute_tool` span: identity and annotation attributes, interval,
`duration_ns`, the turn's `decode_end_ns`, and the call's `name_seen_*` /
`args_closed_*` joined on (run_id, episode_key, turn_index, `specrt.tool.call_index`).
"""

from __future__ import annotations

import json
import warnings
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import pandas as pd

from analysis.load import iter_episode_groups
from specrt.telemetry import semconv as sc

Interval = tuple[int, int]

#: Critical-path categories, in priority order (also the chart category order).
CATEGORIES: Final = ("llm_ttft", "llm_decode", "tool", "client_overhead")

KEY: Final = ["run_id", "episode_key"]
TURN_KEY: Final = ["run_id", "episode_key", "turn_index"]
CALL_KEY: Final = ["run_id", "episode_key", "turn_index", "index"]


# --- stream events ----------------------------------------------------------------------


def is_token_chunk(raw: Mapping[str, Any]) -> bool:
    """A chunk carrying generated content or a tool-call delta (not role/usage only)."""
    for choice in raw.get("choices") or ():
        delta = choice.get("delta") or {}
        if delta.get("content") or delta.get("tool_calls"):
            return True
    return False


def closes_arguments(arguments: str) -> bool:
    """True iff `arguments` is complete JSON and an object (see the module docstring)."""
    try:
        return isinstance(json.loads(arguments), dict)
    except ValueError:
        return False


@dataclass
class ToolCallStream:
    """Stream events of one tool-call index within a turn."""

    index: int
    name: str = ""
    call_id: str = ""
    name_seen_chunk: int | None = None
    name_seen_t_ns: int | None = None
    args_closed_chunk: int | None = None
    args_closed_t_ns: int | None = None
    n_arg_fragments: int = 0
    fragments: list[str] = field(default_factory=list)

    @property
    def arguments(self) -> str:
        return "".join(self.fragments)


@dataclass
class TurnStream:
    """Stream events of one turn."""

    n_chunks: int = 0
    first_token_chunk: int | None = None
    first_token_t_ns: int | None = None
    last_chunk_t_ns: int | None = None
    calls: dict[int, ToolCallStream] = field(default_factory=dict)


def scan_turn(records: Iterable[tuple[int, int, Mapping[str, Any]]]) -> TurnStream:
    """Stream events of one turn from `(chunk_index, t_ns, raw)` records (any order)."""
    turn = TurnStream()
    for chunk_index, t_ns, raw in sorted(records, key=lambda r: r[0]):
        turn.n_chunks += 1
        turn.last_chunk_t_ns = t_ns
        if turn.first_token_chunk is None and is_token_chunk(raw):
            turn.first_token_chunk, turn.first_token_t_ns = chunk_index, t_ns
        for choice in raw.get("choices") or ():
            delta = choice.get("delta") or {}
            for tool_delta in delta.get("tool_calls") or ():
                index = int(tool_delta.get("index", 0))
                call = turn.calls.setdefault(index, ToolCallStream(index))
                if tool_delta.get("id"):
                    call.call_id = str(tool_delta["id"])
                function = tool_delta.get("function") or {}
                name = function.get("name")
                if name:
                    call.name += str(name)
                    if call.name_seen_chunk is None:
                        call.name_seen_chunk, call.name_seen_t_ns = chunk_index, t_ns
                fragment = function.get("arguments")
                if fragment:
                    call.fragments.append(str(fragment))
                    call.n_arg_fragments += 1
                    if call.args_closed_chunk is None and closes_arguments(call.arguments):
                        call.args_closed_chunk, call.args_closed_t_ns = chunk_index, t_ns
    return turn


TURN_STREAM_COLUMNS: Final = [
    *TURN_KEY,
    "n_chunks",
    "first_token_chunk",
    "first_token_t_ns",
    "last_chunk_t_ns",
]
CALL_STREAM_COLUMNS: Final = [
    *CALL_KEY,
    "tool_name",
    "call_id",
    "name_seen_chunk",
    "name_seen_t_ns",
    "args_closed_chunk",
    "args_closed_t_ns",
    "n_arg_fragments",
    "arguments",
    "arguments_valid",
]


@dataclass(frozen=True)
class StreamEvents:
    """`turns`: one row per (episode, turn) with chunks; `calls`: one row per
    (episode, turn, tool-call index) seen in the stream."""

    turns: pd.DataFrame
    calls: pd.DataFrame


def _num(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    return frame


def scan_chunks(chunks: pd.DataFrame) -> StreamEvents:
    """Stream events for every turn in a chunks frame (`analysis.load`)."""
    turn_rows: list[dict[str, Any]] = []
    call_rows: list[dict[str, Any]] = []
    if not chunks.empty:
        for (run_id, key, turn_index), rows in chunks.groupby(TURN_KEY, sort=True):
            records = zip(rows["chunk_index"], rows["t_ns"], rows["raw"], strict=True)
            turn = scan_turn((int(c), int(t), r) for c, t, r in records)
            base = {"run_id": run_id, "episode_key": key, "turn_index": int(turn_index)}
            turn_rows.append(
                {
                    **base,
                    "n_chunks": turn.n_chunks,
                    "first_token_chunk": turn.first_token_chunk,
                    "first_token_t_ns": turn.first_token_t_ns,
                    "last_chunk_t_ns": turn.last_chunk_t_ns,
                }
            )
            for index, call in sorted(turn.calls.items()):
                call_rows.append(
                    {
                        **base,
                        "index": index,
                        "tool_name": call.name,
                        "call_id": call.call_id,
                        "name_seen_chunk": call.name_seen_chunk,
                        "name_seen_t_ns": call.name_seen_t_ns,
                        "args_closed_chunk": call.args_closed_chunk,
                        "args_closed_t_ns": call.args_closed_t_ns,
                        "n_arg_fragments": call.n_arg_fragments,
                        "arguments": call.arguments,
                        "arguments_valid": closes_arguments(call.arguments),
                    }
                )
    turns = pd.DataFrame.from_records(turn_rows, columns=TURN_STREAM_COLUMNS)
    calls = pd.DataFrame.from_records(call_rows, columns=CALL_STREAM_COLUMNS)
    _num(turns, ["first_token_chunk", "first_token_t_ns", "last_chunk_t_ns"])
    _num(calls, ["name_seen_chunk", "name_seen_t_ns", "args_closed_chunk", "args_closed_t_ns"])
    return StreamEvents(turns, calls)


# --- interval arithmetic ----------------------------------------------------------------


def merge_intervals(
    intervals: Iterable[Interval], window: Interval | None = None
) -> list[Interval]:
    """Sorted, disjoint union of `intervals`, clipped to `window`; empty ones dropped."""
    clipped = []
    for start, end in intervals:
        if window is not None:
            start, end = max(start, window[0]), min(end, window[1])
        if end > start:
            clipped.append((start, end))
    clipped.sort()
    merged: list[Interval] = []
    for start, end in clipped:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def union_length(intervals: Iterable[Interval], window: Interval | None = None) -> int:
    return sum(end - start for start, end in merge_intervals(intervals, window))


def intersection_length(a: Iterable[Interval], b: Iterable[Interval]) -> int:
    """|(∪a) ∩ (∪b)|."""
    left, right = merge_intervals(a), merge_intervals(b)
    total, i, j = 0, 0, 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        total += max(0, end - start)
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return total


def complement(intervals: Iterable[Interval], window: Interval) -> list[Interval]:
    """Parts of `window` not covered by `intervals` (e.g. the GPU-idle strip)."""
    gaps: list[Interval] = []
    cursor = window[0]
    for start, end in merge_intervals(intervals, window):
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if window[1] > cursor:
        gaps.append((cursor, window[1]))
    return gaps


def attribute_critical_path(
    window: Interval,
    ttft: Iterable[Interval],
    decode: Iterable[Interval],
    tool: Iterable[Interval],
) -> list[tuple[int, int, str]]:
    """Partition `window` into `(start, end, category)` segments by the priority rule
    (module docstring). Adjacent segments of one category are merged."""
    low, high = window
    if high < low:
        raise ValueError(f"window ends before it starts: {window}")
    unions = [merge_intervals(x, window) for x in (ttft, decode, tool)]
    starts = [[s for s, _ in u] for u in unions]
    points = sorted({low, high, *(p for u in unions for iv in u for p in iv)})

    def active(group: int, at: int) -> bool:
        k = bisect_right(starts[group], at) - 1
        return k >= 0 and unions[group][k][1] > at

    segments: list[tuple[int, int, str]] = []
    for start, end in zip(points, points[1:], strict=False):
        category = next((CATEGORIES[g] for g in range(3) if active(g, start)), CATEGORIES[3])
        if segments and segments[-1][2] == category and segments[-1][1] == start:
            segments[-1] = (segments[-1][0], end, category)
        else:
            segments.append((start, end, category))
    return segments


# --- spans ------------------------------------------------------------------------------


def _intervals(rows: pd.DataFrame, span_type: str) -> list[Interval]:
    picked = rows[rows["span_type"] == span_type]
    return [
        (int(s), int(e))
        for s, e in zip(picked["t_start_ns"], picked["t_end_ns"], strict=True)
        if not (pd.isna(s) or pd.isna(e))
    ]


def _root(rows: pd.DataFrame, key: tuple[str, str]) -> Interval | None:
    roots = rows[rows["span_type"] == "episode"]
    if len(roots) != 1:
        warnings.warn(
            f"episode {key}: {len(roots)} root spans; skipped", RuntimeWarning, stacklevel=3
        )
        return None
    root = roots.iloc[0]
    return int(root["t_start_ns"]), int(root["t_end_ns"])


SEGMENT_COLUMNS: Final = [*KEY, "start_ns", "end_ns", "category"]
CRITICAL_PATH_COLUMNS: Final = [
    *KEY,
    "e2e_ns",
    *(f"{c}_ns" for c in CATEGORIES),
    "gpu_busy_ns",
    "gpu_idle_ns",
    "gpu_idle_frac",
]


def critical_path_segments(spans: pd.DataFrame) -> pd.DataFrame:
    """Critical-path segments of every episode: run_id, episode_key, start_ns, end_ns,
    category. The segments of one episode partition its root interval."""
    rows: list[tuple[Any, ...]] = []
    for key, group in iter_episode_groups(spans):
        window = _root(group, key)
        if window is None:
            continue
        for start, end, category in attribute_critical_path(
            window,
            _intervals(group, "llm_ttft"),
            _intervals(group, "llm_decode"),
            _intervals(group, "execute_tool"),
        ):
            rows.append((*key, start, end, category))
    return pd.DataFrame.from_records(rows, columns=SEGMENT_COLUMNS)


def gpu_idle_segments(spans: pd.DataFrame) -> pd.DataFrame:
    """Intervals of each episode with no `chat` span active: run_id, episode_key,
    start_ns, end_ns (the waterfall's GPU-idle strip)."""
    rows: list[tuple[Any, ...]] = []
    for key, group in iter_episode_groups(spans):
        window = _root(group, key)
        if window is not None:
            rows.extend((*key, s, e) for s, e in complement(_intervals(group, "chat"), window))
    return pd.DataFrame.from_records(rows, columns=[*KEY, "start_ns", "end_ns"])


def critical_path(spans: pd.DataFrame) -> pd.DataFrame:
    """Per episode: e2e_ns, llm_ttft_ns, llm_decode_ns, tool_ns, client_overhead_ns
    (summing exactly to e2e_ns), gpu_busy_ns, gpu_idle_ns and gpu_idle_frac."""
    rows: list[dict[str, Any]] = []
    for key, group in iter_episode_groups(spans):
        window = _root(group, key)
        if window is None:
            continue
        totals = dict.fromkeys(CATEGORIES, 0)
        for start, end, category in attribute_critical_path(
            window,
            _intervals(group, "llm_ttft"),
            _intervals(group, "llm_decode"),
            _intervals(group, "execute_tool"),
        ):
            totals[category] += end - start
        e2e = window[1] - window[0]
        busy = union_length(_intervals(group, "chat"), window)
        rows.append(
            {
                "run_id": key[0],
                "episode_key": key[1],
                "e2e_ns": e2e,
                **{f"{c}_ns": totals[c] for c in CATEGORIES},
                "gpu_busy_ns": busy,
                "gpu_idle_ns": e2e - busy,
                "gpu_idle_frac": (e2e - busy) / e2e if e2e > 0 else float("nan"),
            }
        )
    return pd.DataFrame.from_records(rows, columns=CRITICAL_PATH_COLUMNS)


def _attr(attributes: Any, name: str) -> Any:
    return attributes.get(name) if isinstance(attributes, Mapping) else None


def _float_attr(attributes: Any, name: str) -> float:
    value = _attr(attributes, name)
    return float("nan") if value is None else float(value)


def _in_turns(spans: pd.DataFrame, span_type: str) -> pd.DataFrame:
    picked = spans[(spans["span_type"] == span_type) & spans["turn_index"].notna()].copy()
    picked["turn_index"] = picked["turn_index"].astype("int64")
    picked["t_start_ns"] = picked["t_start_ns"].astype("int64")
    picked["t_end_ns"] = picked["t_end_ns"].astype("int64")
    return picked


TURN_COLUMNS: Final = [
    *TURN_KEY,
    "turn_start_ns",
    "turn_end_ns",
    "is_final",
    "n_tool_calls",
    "context_build_start_ns",
    "context_build_end_ns",
    "chat_start_ns",
    "chat_end_ns",
    "ttft_start_ns",
    "ttft_end_ns",
    "decode_start_ns",
    "decode_end_ns",
    "append_start_ns",
    "append_end_ns",
    "tool_start_ns",
    "tool_end_ns",
    "tool_sum_ns",
    "tool_max_ns",
    "ttft_ns",
    "decode_ns",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "n_chunks",
    "has_chunks",
    "first_token_t_ns",
    "earliest_name_seen_t_ns",
    "earliest_args_closed_t_ns",
]


def turn_table(spans: pd.DataFrame, stream: StreamEvents | None = None) -> pd.DataFrame:
    """One row per `agent.turn` (module docstring). `stream`: from `scan_chunks`; without
    it the chunk-derived columns are NaN and `has_chunks` is False."""
    turns = _in_turns(spans, "turn")
    table = pd.DataFrame(
        {
            "run_id": turns["run_id"],
            "episode_key": turns["episode_key"],
            "turn_index": turns["turn_index"],
            "turn_start_ns": turns["t_start_ns"],
            "turn_end_ns": turns["t_end_ns"],
            "is_final": [_attr(a, sc.IS_FINAL) for a in turns["attributes"]],
            "n_tool_calls": [_float_attr(a, sc.N_TOOL_CALLS) for a in turns["attributes"]],
        }
    )
    for span_type, prefix in (
        ("context_build", "context_build"),
        ("chat", "chat"),
        ("llm_ttft", "ttft"),
        ("llm_decode", "decode"),
        ("append", "append"),
    ):
        part = _in_turns(spans, span_type).groupby(TURN_KEY, as_index=False)
        bounds = part.agg(**{f"{prefix}_start_ns": ("t_start_ns", "min"),
                             f"{prefix}_end_ns": ("t_end_ns", "max")})  # fmt: skip
        table = table.merge(bounds, on=TURN_KEY, how="left")

    tools = _in_turns(spans, "execute_tool")
    tools["duration_ns"] = tools["t_end_ns"] - tools["t_start_ns"]
    tool_stats = tools.groupby(TURN_KEY, as_index=False).agg(
        n_tool_spans=("duration_ns", "size"),
        tool_start_ns=("t_start_ns", "min"),
        tool_end_ns=("t_end_ns", "max"),
        tool_sum_ns=("duration_ns", "sum"),
        tool_max_ns=("duration_ns", "max"),
    )
    table = table.merge(tool_stats, on=TURN_KEY, how="left")
    # agent.turn lacks n_tool_calls when its chat failed; count the tool spans instead.
    counted = table["n_tool_spans"].fillna(0)
    table["n_tool_calls"] = table["n_tool_calls"].fillna(counted)
    table["tool_sum_ns"] = table["tool_sum_ns"].fillna(0)
    table = table.drop(columns=["n_tool_spans"])
    table["ttft_ns"] = table["ttft_end_ns"] - table["ttft_start_ns"]
    table["decode_ns"] = table["decode_end_ns"] - table["decode_start_ns"]

    chats = _in_turns(spans, "chat").drop_duplicates(TURN_KEY)
    chat_attrs = list(chats["attributes"])
    tokens = pd.DataFrame(
        {
            "run_id": chats["run_id"],
            "episode_key": chats["episode_key"],
            "turn_index": chats["turn_index"],
            "input_tokens": [_float_attr(a, sc.GEN_AI_USAGE_INPUT_TOKENS) for a in chat_attrs],
            "cached_tokens": [_float_attr(a, sc.LLM_CACHED_TOKENS) for a in chat_attrs],
            "output_tokens": [_float_attr(a, sc.GEN_AI_USAGE_OUTPUT_TOKENS) for a in chat_attrs],
        }
    )
    table = table.merge(tokens, on=TURN_KEY, how="left")

    events = stream if stream is not None else scan_chunks(_empty_chunks())
    per_turn = events.turns[[*TURN_KEY, "n_chunks", "first_token_t_ns"]]
    earliest = events.calls.groupby(TURN_KEY, as_index=False).agg(
        earliest_name_seen_t_ns=("name_seen_t_ns", "min"),
        earliest_args_closed_t_ns=("args_closed_t_ns", "min"),
    )
    table = table.merge(per_turn, on=TURN_KEY, how="left").merge(earliest, on=TURN_KEY, how="left")
    table["has_chunks"] = table["n_chunks"].notna()
    table["n_chunks"] = pd.to_numeric(table["n_chunks"]).fillna(0).astype("int64")
    table = table.sort_values(TURN_KEY, kind="stable").reset_index(drop=True)
    return _num(table.reindex(columns=TURN_COLUMNS), [
        "context_build_start_ns", "context_build_end_ns", "chat_start_ns", "chat_end_ns",
        "ttft_start_ns", "ttft_end_ns", "decode_start_ns", "decode_end_ns", "append_start_ns",
        "append_end_ns", "tool_start_ns", "tool_end_ns", "tool_max_ns", "ttft_ns", "decode_ns",
        "first_token_t_ns", "earliest_name_seen_t_ns", "earliest_args_closed_t_ns",
    ])  # fmt: skip


TOOL_COLUMNS: Final = [
    *TURN_KEY,
    "call_index",
    "tool_name",
    "call_id",
    "read_only",
    "side_effecting",
    "outcome",
    "dispatch",
    "speculative",
    "injected_latency_s",
    "t_start_ns",
    "t_end_ns",
    "duration_ns",
    "decode_end_ns",
    "has_chunks",
    "name_seen_chunk",
    "name_seen_t_ns",
    "args_closed_chunk",
    "args_closed_t_ns",
]


def tool_table(spans: pd.DataFrame, stream: StreamEvents | None = None) -> pd.DataFrame:
    """One row per `execute_tool` span (module docstring)."""
    tools = _in_turns(spans, "execute_tool")
    attrs = list(tools["attributes"])
    table = pd.DataFrame(
        {
            "run_id": tools["run_id"],
            "episode_key": tools["episode_key"],
            "turn_index": tools["turn_index"],
            "call_index": [_float_attr(a, sc.TOOL_CALL_INDEX) for a in attrs],
            "tool_name": [_attr(a, sc.GEN_AI_TOOL_NAME) for a in attrs],
            "call_id": [_attr(a, sc.GEN_AI_TOOL_CALL_ID) for a in attrs],
            "read_only": [_attr(a, sc.TOOL_READ_ONLY) is True for a in attrs],
            "side_effecting": [_attr(a, sc.TOOL_SIDE_EFFECTING) is True for a in attrs],
            "outcome": [_attr(a, sc.TOOL_OUTCOME) for a in attrs],
            "dispatch": [_attr(a, sc.TOOL_DISPATCH) for a in attrs],
            "speculative": [_attr(a, sc.TOOL_SPECULATIVE) is True for a in attrs],
            "injected_latency_s": [_float_attr(a, sc.TOOL_INJECTED_LATENCY_S) for a in attrs],
            "t_start_ns": tools["t_start_ns"],
            "t_end_ns": tools["t_end_ns"],
            "duration_ns": tools["t_end_ns"] - tools["t_start_ns"],
        }
    )
    decode = _in_turns(spans, "llm_decode").groupby(TURN_KEY, as_index=False)
    table = table.merge(decode.agg(decode_end_ns=("t_end_ns", "max")), on=TURN_KEY, how="left")

    events = stream if stream is not None else scan_chunks(_empty_chunks())
    with_chunks = events.turns[TURN_KEY].assign(has_chunks=True)
    table = table.merge(with_chunks, on=TURN_KEY, how="left")
    table["has_chunks"] = table["has_chunks"].eq(True)
    calls = events.calls[[*CALL_KEY, "name_seen_chunk", "name_seen_t_ns", "args_closed_chunk",
                          "args_closed_t_ns"]].rename(columns={"index": "call_index"})  # fmt: skip
    calls["call_index"] = calls["call_index"].astype("float64")
    table = table.merge(calls, on=[*TURN_KEY, "call_index"], how="left")
    table = table.sort_values([*TURN_KEY, "t_start_ns"], kind="stable").reset_index(drop=True)
    return _num(table.reindex(columns=TOOL_COLUMNS), ["decode_end_ns"])


def _empty_chunks() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["run_id", "episode_key", "turn_index", "chunk_index", "t_ns", "raw"]
    )


def check_sums(critical: pd.DataFrame, tolerance: float = 0.01) -> pd.Series:
    """Per episode: True iff the four categories sum to E2E within `tolerance` (relative;
    phases.md check 2). Exact by construction; this guards against regressions."""
    total = critical[[f"{c}_ns" for c in CATEGORIES]].sum(axis=1)
    e2e = critical["e2e_ns"].astype("float64")
    return pd.Series(np.abs(total - e2e) <= tolerance * e2e, index=critical.index)
