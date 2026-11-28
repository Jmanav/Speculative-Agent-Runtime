"""Read run directories (ADR 0006) into pandas.

phases.md step 1.7 (loader) and step 1.8 (completed-key filtering). The file formats are
pinned by `docs/adr/0006-run-directory-and-telemetry-formats.md`.

What is kept
------------
An episode counts only if its key has a summary line in `episodes.jsonl` (that line is
written last, so its presence marks the episode complete) and the line does not say
`warmup: true`. Rows of every other file (`spans.jsonl`, `chunks.jsonl`,
`vllm_metrics.jsonl`) are kept only for those keys. Everything dropped is listed in
`Run.excluded` with the reason (`incomplete` or `warmup`).

Several attempts at one key
---------------------------
A run that is killed or stopped and then resumed can leave rows of an abandoned attempt
under the same `episode_key` as the attempt that later completed (an abandoned
`EpisodeTrace` still emits its spans; the runner may have written chunks before dying).
Filtering by key alone would mix the two, so:

- spans: one trace per attempt (ADR 0006). The trace whose `agent.episode` root starts at
  the summary line's `wall_origin_ns` (the root's `start_unix_ns` is exactly
  `wall_origin_ns`, by the clock rule) is kept. If no root matches, or the summary has no
  `wall_origin_ns`, the trace whose root comes last in the file is kept.
- chunks: an attempt writes its turns in order, so `(turn_index, chunk_index)` increases
  strictly within one attempt. Wherever it does not increase, a new attempt starts; the
  last attempt is kept (the completed attempt is the last one, because resume skips keys
  that already have a summary line).
- vllm_metrics: the last line per key is kept.
- episodes: two summary lines for one key is a runner bug (phases.md check 4: no
  duplicate keys) and raises `ValueError` instead of being silently resolved.

Damaged lines
-------------
A line that is not a JSON object is skipped and listed in `Run.bad_lines`. A torn final
line (no trailing newline: the process died mid-write) is expected after a kill and is
skipped silently. A bad line anywhere else also raises a `RuntimeWarning`.

Frames (every frame has `run_id` as its first column)
-----------------------------------------------------
- `episodes`: one row per kept episode; one column per summary field (ADR 0006 list),
  `turns` stays a list column.
- `spans`: one row per span of the kept trace, with the ADR 0006 line fields (minus
  `resource`, which is the same on every line), `attributes` as a dict column, `events`
  as a list column, plus `span_type` (see `span_type_of`) and `turn_index` (the
  `specrt.turn_index` of the enclosing `agent.turn`, `<NA>` outside a turn).
- `chunks`: `episode_key, turn_index, chunk_index, t_ns, raw`; `raw` is the chunk dict.
- `vllm_metrics`: the line fields, plus one `delta.<counter>` column per counter found in
  `delta` (NaN where the delta is missing).
- `configs` / `envs`: `config.yaml` / `env.json` per run id (None when absent).
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from specrt.telemetry import semconv as sc

EPISODES_FILE = "episodes.jsonl"
SPANS_FILE = "spans.jsonl"
CHUNKS_FILE = "chunks.jsonl"
VLLM_METRICS_FILE = "vllm_metrics.jsonl"
CONFIG_FILE = "config.yaml"
ENV_FILE = "env.json"

SPAN_COLUMNS = (
    "run_id",
    "episode_key",
    "trace_id",
    "span_id",
    "parent_span_id",
    "name",
    "span_type",
    "kind",
    "status",
    "turn_index",
    "t_start_ns",
    "t_end_ns",
    "start_unix_ns",
    "end_unix_ns",
    "attributes",
    "events",
)
CHUNK_COLUMNS = ("run_id", "episode_key", "turn_index", "chunk_index", "t_ns", "raw")
VLLM_COLUMNS = ("run_id", "episode_key", "valid_for_episode", "error", "before", "after", "delta")
EXCLUDED_COLUMNS = ("run_id", "episode_key", "reason")

# span_type values. "chat" is `chat {model}`; "execute_tool" is `execute_tool {tool}`.
SPAN_TYPES = {
    sc.SPAN_EPISODE: "episode",
    sc.SPAN_TURN: "turn",
    sc.SPAN_CONTEXT_BUILD: "context_build",
    sc.SPAN_LLM_TTFT: "llm_ttft",
    sc.SPAN_LLM_DECODE: "llm_decode",
    sc.SPAN_APPEND: "append",
    sc.SPAN_PREDICT: "predict",
}
_TOOL_PREFIX = sc.execute_tool_span_name("")
_CHAT_PREFIX = sc.chat_span_name("")
_SPECULATE_PREFIX = sc.speculate_span_name("")


@dataclass(frozen=True)
class BadLine:
    """A skipped line. `final`: the last line of the file, without a trailing newline."""

    path: Path
    line_no: int  # 1-based
    final: bool
    reason: str


@dataclass
class Run:
    """One or more run directories, filtered to completed, non-warmup episodes."""

    episodes: pd.DataFrame
    spans: pd.DataFrame
    chunks: pd.DataFrame
    vllm_metrics: pd.DataFrame
    configs: dict[str, Any] = field(default_factory=dict)
    envs: dict[str, Any] = field(default_factory=dict)
    paths: dict[str, Path] = field(default_factory=dict)
    excluded: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=list(EXCLUDED_COLUMNS))
    )
    bad_lines: list[BadLine] = field(default_factory=list)

    @property
    def run_ids(self) -> list[str]:
        return list(self.paths)


def span_type_of(name: str, attributes: Mapping[str, Any] | None = None) -> str:
    """Classify a span by its §1.6 name: episode, turn, context_build, chat, llm_ttft,
    llm_decode, execute_tool, append, speculate, predict, or other."""
    if name in SPAN_TYPES:
        return SPAN_TYPES[name]
    if name.startswith(_TOOL_PREFIX):
        return "execute_tool"
    if name.startswith(_SPECULATE_PREFIX):
        return "speculate"
    attrs = attributes or {}
    if name.startswith(_CHAT_PREFIX) or attrs.get(sc.GEN_AI_OPERATION_NAME) == "chat":
        return "chat"
    return "other"


# --- reading ----------------------------------------------------------------------------


def read_jsonl(path: Path, bad: list[BadLine] | None = None) -> list[dict[str, Any]]:
    """Parse a JSONL file into dicts, skipping (and recording in `bad`) damaged lines.
    A missing file reads as empty."""
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("rb") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            final = not line.endswith(b"\n")  # only the file's last line can lack one
            try:
                obj = json.loads(line)
            except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError
                reason = f"not JSON: {exc}"
            else:
                if isinstance(obj, dict):
                    rows.append(obj)
                    continue
                reason = f"not a JSON object: {type(obj).__name__}"
            entry = BadLine(path, line_no, final, reason)
            if bad is not None:
                bad.append(entry)
            if not final:
                warnings.warn(
                    f"{path}:{line_no}: skipped damaged line ({reason})",
                    RuntimeWarning,
                    stacklevel=2,
                )
    return rows


def _turn_indices(lines: Sequence[Mapping[str, Any]]) -> list[int | None]:
    """`specrt.turn_index` of each span's nearest `agent.turn` ancestor (itself included)."""
    by_id: dict[tuple[Any, Any], Mapping[str, Any]] = {
        (line.get("trace_id"), line.get("span_id")): line for line in lines
    }
    cache: dict[tuple[Any, Any], int | None] = {}

    def resolve(key: tuple[Any, Any]) -> int | None:
        path: list[tuple[Any, Any]] = []
        found: int | None = None
        while key in by_id and key not in cache:
            line = by_id[key]
            path.append(key)
            if line.get("name") == sc.SPAN_TURN:
                value = (line.get("attributes") or {}).get(sc.TURN_INDEX)
                found = None if value is None else int(value)
                break
            parent = line.get("parent_span_id")
            if parent is None:
                break
            key = (line.get("trace_id"), parent)
        else:
            found = cache.get(key)
        for item in path:
            cache[item] = found
        return found

    return [resolve((line.get("trace_id"), line.get("span_id"))) for line in lines]


def spans_from_lines(lines: Iterable[Mapping[str, Any]], run_id: str = "") -> pd.DataFrame:
    """A spans frame (see the module docstring) from spans.jsonl line dicts, unfiltered.
    Also used by tests to build span timelines by hand."""
    lines = list(lines)
    turn_index = _turn_indices(lines)
    records = []
    for line, turn in zip(lines, turn_index, strict=True):
        attributes = dict(line.get("attributes") or {})
        name = str(line.get("name", ""))
        records.append(
            {
                "run_id": run_id,
                "episode_key": line.get("episode_key"),
                "trace_id": line.get("trace_id"),
                "span_id": line.get("span_id"),
                "parent_span_id": line.get("parent_span_id"),
                "name": name,
                "span_type": span_type_of(name, attributes),
                "kind": line.get("kind"),
                "status": line.get("status"),
                "turn_index": turn,
                "t_start_ns": line.get("t_start_ns"),
                "t_end_ns": line.get("t_end_ns"),
                "start_unix_ns": line.get("start_unix_ns"),
                "end_unix_ns": line.get("end_unix_ns"),
                "attributes": attributes,
                "events": list(line.get("events") or []),
            }
        )
    frame = pd.DataFrame.from_records(records, columns=list(SPAN_COLUMNS))
    frame["turn_index"] = frame["turn_index"].astype("Int64")
    for column in ("t_start_ns", "t_end_ns", "start_unix_ns", "end_unix_ns"):
        frame[column] = pd.to_numeric(frame[column]).astype("Int64")
    return frame


def chunks_from_lines(lines: Iterable[Mapping[str, Any]], run_id: str = "") -> pd.DataFrame:
    """A chunks frame from chunks.jsonl line dicts, unfiltered."""
    records = [
        {
            "run_id": run_id,
            "episode_key": line.get("episode_key"),
            "turn_index": line.get("turn_index"),
            "chunk_index": line.get("chunk_index"),
            "t_ns": line.get("t_ns"),
            "raw": line.get("raw") or {},
        }
        for line in lines
    ]
    frame = pd.DataFrame.from_records(records, columns=list(CHUNK_COLUMNS))
    for column in ("turn_index", "chunk_index", "t_ns"):
        frame[column] = pd.to_numeric(frame[column]).astype("int64")
    return frame


def _select_traces(
    lines: list[dict[str, Any]], wall_origins: Mapping[str, int | None]
) -> list[dict[str, Any]]:
    """Keep, per episode key, the spans of one trace (see "Several attempts")."""
    roots: dict[str, list[dict[str, Any]]] = {}
    for line in lines:
        if line.get("name") == sc.SPAN_EPISODE and line.get("parent_span_id") is None:
            roots.setdefault(str(line.get("episode_key")), []).append(line)
    chosen: dict[str, Any] = {}
    for key, candidates in roots.items():
        origin = wall_origins.get(key)
        match = [r for r in candidates if origin is not None and r.get("start_unix_ns") == origin]
        chosen[key] = (match or candidates)[-1].get("trace_id")
    return [
        line for line in lines if chosen.get(str(line.get("episode_key"))) == line.get("trace_id")
    ]


def _last_chunk_attempts(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep, per episode key, the chunk lines of the last attempt (see "Several attempts")."""
    by_key: dict[str, list[dict[str, Any]]] = {}
    for line in lines:
        by_key.setdefault(str(line.get("episode_key")), []).append(line)
    kept: list[dict[str, Any]] = []
    for key_lines in by_key.values():
        start = 0
        previous: tuple[int, int] | None = None
        for position, line in enumerate(key_lines):
            current = (int(line.get("turn_index", 0)), int(line.get("chunk_index", 0)))
            if previous is not None and current <= previous:
                start = position
            previous = current
        kept.extend(key_lines[start:])
    return kept


def _vllm_frame(lines: list[dict[str, Any]], run_id: str) -> pd.DataFrame:
    last: dict[str, dict[str, Any]] = {}
    for line in lines:
        last[str(line.get("episode_key"))] = line
    records = []
    counters: list[str] = []
    for line in last.values():
        record = {"run_id": run_id, **{c: line.get(c) for c in VLLM_COLUMNS[1:]}}
        for name, value in (line.get("delta") or {}).items():
            column = f"delta.{name}"
            if column not in counters:
                counters.append(column)
            record[column] = value
        records.append(record)
    return pd.DataFrame.from_records(records, columns=[*VLLM_COLUMNS, *counters])


def _load_one(path: Path, *, with_chunks: bool, include_warmup: bool) -> Run:
    bad: list[BadLine] = []
    summaries = read_jsonl(path / EPISODES_FILE, bad)
    for line in summaries:
        if "episode_key" not in line:
            raise ValueError(f"{path / EPISODES_FILE}: summary line without episode_key")
    run_id = next((str(s["run_id"]) for s in summaries if s.get("run_id")), path.name)

    seen: set[str] = set()
    for line in summaries:
        key = str(line["episode_key"])
        if key in seen:
            raise ValueError(f"{path / EPISODES_FILE}: duplicate episode_key {key}")
        seen.add(key)
    warmup = {str(s["episode_key"]) for s in summaries if s.get("warmup") is True}
    kept_summaries = [s for s in summaries if include_warmup or str(s["episode_key"]) not in warmup]
    keys = {str(s["episode_key"]) for s in kept_summaries}
    wall_origins = {str(s["episode_key"]): s.get("wall_origin_ns") for s in kept_summaries}

    span_lines = read_jsonl(path / SPANS_FILE, bad)
    chunk_lines = read_jsonl(path / CHUNKS_FILE, bad) if with_chunks else []
    vllm_lines = read_jsonl(path / VLLM_METRICS_FILE, bad)

    present = {str(line.get("episode_key")) for line in (*span_lines, *chunk_lines, *vllm_lines)}
    present.discard("None")
    excluded = [(run_id, k, "warmup") for k in sorted(warmup) if not include_warmup]
    excluded += [(run_id, k, "incomplete") for k in sorted(present - seen)]

    def kept(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [line for line in lines if str(line.get("episode_key")) in keys]

    episodes = pd.DataFrame.from_records(kept_summaries)
    if "episode_key" not in episodes.columns:
        episodes["episode_key"] = pd.Series(dtype=object)
    episodes = episodes.drop(columns=["run_id"], errors="ignore")
    episodes.insert(0, "run_id", run_id)

    configs: dict[str, Any] = {run_id: None}
    if (path / CONFIG_FILE).exists():
        configs[run_id] = yaml.safe_load((path / CONFIG_FILE).read_text(encoding="utf-8"))
    envs: dict[str, Any] = {run_id: None}
    if (path / ENV_FILE).exists():
        envs[run_id] = json.loads((path / ENV_FILE).read_text(encoding="utf-8"))

    return Run(
        episodes=episodes,
        spans=spans_from_lines(_select_traces(kept(span_lines), wall_origins), run_id),
        chunks=chunks_from_lines(_last_chunk_attempts(kept(chunk_lines)), run_id),
        vllm_metrics=_vllm_frame(kept(vllm_lines), run_id),
        configs=configs,
        envs=envs,
        paths={run_id: path},
        excluded=pd.DataFrame.from_records(excluded, columns=list(EXCLUDED_COLUMNS)),
        bad_lines=bad,
    )


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        return frames[0]
    if len(non_empty) == 1:
        return non_empty[0].reset_index(drop=True)
    return pd.concat(non_empty, ignore_index=True, sort=False)


def load_runs(
    paths: Iterable[str | Path], *, with_chunks: bool = True, include_warmup: bool = False
) -> Run:
    """Load several run directories and concatenate their frames (`run_id` tells them
    apart; join keys across frames are `(run_id, episode_key)`). Two directories with the
    same run id raise `ValueError`. `with_chunks=False` skips chunks.jsonl (the largest
    file) when only spans are needed. `include_warmup=True` keeps warmup episodes."""
    runs = [
        _load_one(Path(p), with_chunks=with_chunks, include_warmup=include_warmup) for p in paths
    ]
    if not runs:
        raise ValueError("no run directories given")
    merged_paths: dict[str, Path] = {}
    for run in runs:
        for run_id, path in run.paths.items():
            if run_id in merged_paths:
                raise ValueError(f"run id {run_id!r} appears in {merged_paths[run_id]} and {path}")
            merged_paths[run_id] = path
    return Run(
        episodes=_concat([r.episodes for r in runs]),
        spans=_concat([r.spans for r in runs]),
        chunks=_concat([r.chunks for r in runs]),
        vllm_metrics=_concat([r.vllm_metrics for r in runs]),
        configs={k: v for r in runs for k, v in r.configs.items()},
        envs={k: v for r in runs for k, v in r.envs.items()},
        paths=merged_paths,
        excluded=_concat([r.excluded for r in runs]),
        bad_lines=[b for r in runs for b in r.bad_lines],
    )


def load_run(path: str | Path, *, with_chunks: bool = True, include_warmup: bool = False) -> Run:
    """Load one run directory `bench/results/<run_id>/` (ADR 0006)."""
    return load_runs([path], with_chunks=with_chunks, include_warmup=include_warmup)


def iter_episode_groups(
    frame: pd.DataFrame,
) -> Iterator[tuple[tuple[str, str], pd.DataFrame]]:
    """`((run_id, episode_key), rows)` per episode, in sorted key order."""
    if frame.empty:
        return
    for key, rows in frame.groupby(["run_id", "episode_key"], sort=True):
        yield (str(key[0]), str(key[1])), rows
