"""Opportunity table: upper bounds on what mechanisms A–D could recover, from baseline data.

phases.md step 1.7. Inputs are the frames of `analysis.load` and the tables of
`analysis.derive`. Times are ns internally and seconds (`*_s`) in the output. Every value
is computed from a run directory; nothing here is a measured constant.

Notation, per episode e and turn t (0-based `turn_index`; phases.md "turn 1" is t = 0):
    calls i of turn t: `execute_tool` spans with duration d_i = t_end - t_start
    E_t   = end of the turn's `llm.decode` span (the last chunk received)
    c_i   = args_closed time of call i (derive: first chunk at which its accumulated
            arguments parse as a JSON object), joined on `specrt.tool.call_index`
    in_t, cached_t = `gen_ai.usage.input_tokens`, `specrt.llm.cached_tokens` of the turn's
            chat span (NaN when absent: "not reported" is never treated as 0)
    ttft_t = duration of the turn's `llm.ttft` span

A: eager dispatch (`A_eager_s`, `A_eager_all_s`)
------------------------------------------------
    A_i = min(d_i, max(0, E_t - c_i))        A = Σ_t Σ_{eligible i} A_i

A call "could start earlier" when its arguments closed before the stream ended
(c_i < E_t): eager dispatch could start it at c_i instead of after E_t, so it hides at
most E_t - c_i of its own duration, and never more than d_i. A call whose arguments
closed at the last chunk (an end-of-message parser) or never parsed (dispatch falls
back to post-stream, phases.md Phase 2 decision 3) gets A_i = 0. If the turn has no
chunks in chunks.jsonl at all, A_i is unknown and the episode's A is NaN.

Eligibility: `A_eager_s` counts read-only calls only (`specrt.tool.read_only`), the
Phase 2 default eager policy (decision 5); `A_eager_all_s` counts every call
(`eager_side_effects=True`).

Why this is an upper bound for eager dispatch with calls still run one at a time: call
i cannot start before c_i, so at least d_i - max(0, E_t - c_i) of it runs after E_t; the
calls do not overlap, so the tool phase after E_t lasts at least the sum of those, and the
saving over the baseline (Σ d_i after E_t) is at most Σ_i min(d_i, max(0, E_t - c_i)).
Gaps between E_t and the first tool start in the baseline (stream close, loop overhead)
are not counted. A and D are separate bounds and are not additive.

D: concurrency (`D_concurrency_s`)
----------------------------------
    D = Σ_{t : n_t ≥ 2} (Σ_i d_i - max_i d_i)

Running a turn's calls concurrently ends them when the longest one ends instead of
after their sum. All calls count (same-turn calls are independent by construction,
Phase 2 decision 8).

C: cache (`C_cache_tokens`, `C_ttft_gap_s`)
-------------------------------------------
For each turn t ≥ 1 (there is no previous prompt at t = 0):

    present_t = min(in_{t-1}, in_t)
    C_tokens_t = max(0, present_t - cached_t)
    C_ttft_t   = max(0, ttft_t - ttft_0)

`present_t` is the number of the current prompt's tokens that were already in the
previous turn's prompt: the loop only appends to history, so the previous prompt is a
prefix of the current one (the min only guards against a shrinking prompt). Cached tokens
are a prefix of the current prompt, so the uncached part of that shared prefix is
present_t - min(cached_t, present_t). With a volatile header (Phase 3 arm) the prefix is
no longer shared token for token, but the tokens are still "present", which is what C
asks for. `C_tokens_t` is NaN when in_{t-1}, in_t or cached_t is NaN.

`C_ttft_t` is the extra TTFT of turn t over the episode's first turn, floored at 0: the
most a perfect prefix cache could take off that turn's TTFT under the reading that
turn 1's TTFT is the floor. It is a time view of the same waste, not a bound derived from
the token count. NaN when either TTFT is missing (a failed chat).

    C_cache_tokens = Σ_{t≥1} C_tokens_t     C_ttft_gap_s = Σ_{t≥1} C_ttft_t
Either sum is NaN if any of its terms is NaN; a one-turn episode has 0.

B: speculation (`B_speculation_s`)
----------------------------------
    B = |U_ro ∩ T|

U_ro is the union of the `execute_tool` spans with `specrt.tool.read_only` true and
t ≥ 1 ("from turn 2 onward"); T is the union of the episode's critical-path segments in
category `tool` (derive). In the serial baseline this is Σ d_i over those calls; when
tools overlap LLM time or each other (later phases), only time that is on the critical
path as tool time, counted once, is included.

Overhead (`overhead_s`)
-----------------------
    overhead = client_overhead on the critical path (derive.critical_path)

Shares and aggregation
----------------------
Per episode, `<metric>_share = <metric>_s / e2e_s`, where `e2e_s` is the root span's
duration (derive), not the summary line's `e2e_s`.

`aggregate(per_episode, by=...)` groups episodes (default by arm, workload, latency
profile and latency scale; NaN keys are kept as their own group) and reports, per metric:
`n` (episodes with a value), `median`, `p95` (pandas `quantile(0.95)`, linear
interpolation), `mean`, and, for time metrics, `share_of_e2e = Σ metric / Σ e2e_s` over
the episodes where the metric is known (pooled time share, not a mean of shares).
NaN values are skipped by the statistics and counted out of `n`.

CLI
---
    python -m analysis.opportunity <run_dir> [<run_dir> ...] [--per-episode]
                                   [--out table.csv | table.md]
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from analysis import derive
from analysis.load import Run, iter_episode_groups, load_runs
from specrt.telemetry import semconv as sc

NS_PER_S: Final = 1e9
KEY: Final = ["run_id", "episode_key"]
TURN_KEY: Final = ["run_id", "episode_key", "turn_index"]

#: Output metrics: (column, unit). Time metrics also get a `<name>_share` column.
METRICS: Final = (
    ("e2e_s", "s"),
    ("A_eager_s", "s"),
    ("A_eager_all_s", "s"),
    ("D_concurrency_s", "s"),
    ("C_cache_tokens", "tokens"),
    ("C_ttft_gap_s", "s"),
    ("B_speculation_s", "s"),
    ("overhead_s", "s"),
)
DEFAULT_BY: Final = ("arm", "workload", "latency_profile", "latency_scale")
EPISODE_META: Final = (
    "arm",
    "workload",
    "task_id",
    "repeat",
    "latency_profile",
    "latency_scale",
    "success",
    "n_turns",
    "n_tool_calls",
)


def _sum_or_nan(values: pd.Series, group: Sequence[pd.Series]) -> pd.Series:
    """Group sum that is NaN when any term is NaN."""
    total = values.fillna(0).groupby(group).sum()
    missing = values.isna().groupby(group).any()
    return total.where(~missing, np.nan)


def call_opportunities(tools: pd.DataFrame) -> pd.DataFrame:
    """Per call: `A_ns` (min(d, max(0, E - c)), 0 if c unknown, NaN without chunks)."""
    table = tools.copy()
    slack = (table["decode_end_ns"] - table["args_closed_t_ns"]).clip(lower=0)
    a_ns = np.minimum(table["duration_ns"].astype("float64"), slack).fillna(0.0)
    table["A_ns"] = a_ns.where(table["has_chunks"], np.nan)
    return table


def turn_opportunities(turns: pd.DataFrame, tools: pd.DataFrame) -> pd.DataFrame:
    """Per turn: A_ns, A_all_ns, D_ns, present_tokens, C_tokens, C_ttft_ns (module docstring)."""
    table = turns[[*TURN_KEY, "n_tool_calls", "tool_sum_ns", "tool_max_ns", "ttft_ns",
                   "input_tokens", "cached_tokens"]].copy()  # fmt: skip
    calls = call_opportunities(tools)
    if calls.empty:
        a = pd.DataFrame(columns=[*TURN_KEY, "A_ns", "A_all_ns"])
    else:
        group = [calls[k] for k in TURN_KEY]
        read_only = calls["A_ns"].where(calls["read_only"], 0.0)  # ineligible calls add 0
        a = pd.DataFrame(
            {"A_ns": _sum_or_nan(read_only, group), "A_all_ns": _sum_or_nan(calls["A_ns"], group)}
        ).reset_index()
    table = table.merge(a, on=TURN_KEY, how="left", indicator=True)
    no_calls = table.pop("_merge") == "left_only"
    for column in ("A_ns", "A_all_ns"):  # a turn without tool spans adds 0; unknown stays NaN
        table[column] = table[column].astype("float64")
        table.loc[no_calls, column] = 0.0
    many = table["n_tool_calls"] >= 2
    table["D_ns"] = (table["tool_sum_ns"] - table["tool_max_ns"]).where(many, 0.0).fillna(0.0)

    # The previous turn is turn_index - 1 of the same episode; the TTFT reference is turn 0.
    previous = table[[*TURN_KEY, "input_tokens"]].rename(columns={"input_tokens": "previous_in"})
    previous["turn_index"] = previous["turn_index"] + 1
    table = table.merge(previous, on=TURN_KEY, how="left")
    first = table.loc[table["turn_index"] == 0, [*KEY, "ttft_ns"]]
    table = table.merge(first.rename(columns={"ttft_ns": "first_ttft_ns"}), on=KEY, how="left")
    later = table["turn_index"] >= 1
    present = np.minimum(table["previous_in"], table["input_tokens"])  # NaN if either is NaN
    table["present_tokens"] = present.where(later, np.nan)
    table["C_tokens"] = (present - table["cached_tokens"]).clip(lower=0).where(later, np.nan)
    table["C_ttft_ns"] = (table["ttft_ns"] - table["first_ttft_ns"]).clip(lower=0)
    table["C_ttft_ns"] = table["C_ttft_ns"].where(later, np.nan)
    table = table.drop(columns=["previous_in", "first_ttft_ns"])
    return table.sort_values(TURN_KEY, kind="stable").reset_index(drop=True)


def _speculation_ns(spans: pd.DataFrame, segments: pd.DataFrame) -> dict[tuple[str, str], int]:
    tool_segments: dict[tuple[str, str], list[derive.Interval]] = {}
    for key, rows in iter_episode_groups(segments[segments["category"] == "tool"]):
        tool_segments[key] = list(zip(rows["start_ns"], rows["end_ns"], strict=True))
    result: dict[tuple[str, str], int] = {}
    tools = spans[(spans["span_type"] == "execute_tool") & spans["turn_index"].notna()]
    for key, rows in iter_episode_groups(tools):
        ro = rows[[a.get(sc.TOOL_READ_ONLY) is True for a in rows["attributes"]]]
        ro = ro[ro["turn_index"] >= 1]
        intervals = [
            (int(s), int(e)) for s, e in zip(ro["t_start_ns"], ro["t_end_ns"], strict=True)
        ]
        result[key] = derive.intersection_length(intervals, tool_segments.get(key, []))
    return result


def episode_opportunities(run: Run) -> pd.DataFrame:
    """The per-episode opportunity table (module docstring), one row per kept episode."""
    stream = derive.scan_chunks(run.chunks)
    turns = derive.turn_table(run.spans, stream)
    tools = derive.tool_table(run.spans, stream)
    critical = derive.critical_path(run.spans)
    segments = derive.critical_path_segments(run.spans)
    per_turn = turn_opportunities(turns, tools)

    group = [per_turn[k] for k in KEY]
    sums = pd.DataFrame(
        {
            "A_eager_ns": _sum_or_nan(per_turn["A_ns"], group),
            "A_eager_all_ns": _sum_or_nan(per_turn["A_all_ns"], group),
            "D_concurrency_ns": per_turn["D_ns"].groupby(group).sum(),
        }
    ).reset_index()
    # C counts turns t >= 1 only (turn 0 has no previous prompt; its rows are NaN by
    # definition). An episode with no such turn has nothing to reuse: 0, not NaN.
    later = per_turn[per_turn["turn_index"] >= 1]
    later_group = [later[k] for k in KEY]
    c_sums = pd.DataFrame(
        {
            "C_cache_tokens": _sum_or_nan(later["C_tokens"], later_group),
            "C_ttft_gap_ns": _sum_or_nan(later["C_ttft_ns"], later_group),
        }
    ).reset_index()
    sums = sums.merge(c_sums, on=KEY, how="left", indicator=True)
    one_turn = sums.pop("_merge") == "left_only"
    sums.loc[one_turn, ["C_cache_tokens", "C_ttft_gap_ns"]] = 0.0

    speculation = _speculation_ns(run.spans, segments)
    critical["B_speculation_ns"] = [
        float(speculation.get((r, k), 0))
        for r, k in zip(critical["run_id"], critical["episode_key"], strict=True)
    ]

    meta_columns = [c for c in EPISODE_META if c in run.episodes.columns]
    table = run.episodes[[*KEY, *meta_columns]].merge(critical, on=KEY, how="left")
    table = table.merge(sums, on=KEY, how="left")
    out = table[[*KEY, *meta_columns]].copy()
    out["e2e_s"] = table["e2e_ns"] / NS_PER_S
    for name, source in (
        ("A_eager_s", "A_eager_ns"),
        ("A_eager_all_s", "A_eager_all_ns"),
        ("D_concurrency_s", "D_concurrency_ns"),
        ("C_ttft_gap_s", "C_ttft_gap_ns"),
        ("B_speculation_s", "B_speculation_ns"),
        ("overhead_s", "client_overhead_ns"),
    ):
        out[name] = table[source].astype("float64") / NS_PER_S
    out["C_cache_tokens"] = table["C_cache_tokens"].astype("float64")
    for category in derive.CATEGORIES:
        out[f"cp_{category}_s"] = table[f"{category}_ns"].astype("float64") / NS_PER_S
    out["gpu_idle_frac"] = table["gpu_idle_frac"]
    for name, unit in METRICS:
        if unit == "s" and name != "e2e_s":
            out[name.removesuffix("_s") + "_share"] = out[name] / out["e2e_s"]
    return out


def aggregate(per_episode: pd.DataFrame, by: Sequence[str] = DEFAULT_BY) -> pd.DataFrame:
    """Per group and metric: n, median, p95, mean, share_of_e2e (module docstring)."""
    keys = [k for k in by if k in per_episode.columns]
    rows = []
    grouped = per_episode.groupby(keys, dropna=False, sort=True) if keys else [((), per_episode)]
    for group_key, frame in grouped:
        values = group_key if isinstance(group_key, tuple) else (group_key,)
        for name, unit in METRICS:
            series = frame[name].astype("float64")
            known = series.notna()
            share = math.nan
            if unit == "s":
                e2e = frame.loc[known, "e2e_s"].sum()
                share = float(series[known].sum() / e2e) if e2e > 0 else math.nan
            rows.append(
                {
                    **dict(zip(keys, values, strict=True)),
                    "metric": name,
                    "unit": unit,
                    "n": int(known.sum()),
                    "median": series.median(),
                    "p95": series.quantile(0.95),
                    "mean": series.mean(),
                    "share_of_e2e": share,
                }
            )
    return pd.DataFrame.from_records(
        rows, columns=[*keys, "metric", "unit", "n", "median", "p95", "mean", "share_of_e2e"]
    )


def opportunity_table(run: Run, by: Sequence[str] = DEFAULT_BY) -> pd.DataFrame:
    """The aggregated opportunity table of a loaded run."""
    return aggregate(episode_opportunities(run), by)


def _format(value: object) -> str:
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.4g}"
    return str(value)


def to_markdown(table: pd.DataFrame) -> str:
    """A GitHub-flavoured Markdown table (no `tabulate` dependency)."""
    header = [str(c) for c in table.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join(_format(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m analysis.opportunity", description="Opportunity table (phases.md 1.7)."
    )
    parser.add_argument("run_dirs", nargs="+", type=Path, help="bench/results/<run_id> dirs")
    parser.add_argument("--per-episode", action="store_true", help="per-episode rows instead")
    parser.add_argument("--out", type=Path, help="also write the table (.csv or .md)")
    args = parser.parse_args(argv)

    run = load_runs(args.run_dirs)
    per_episode = episode_opportunities(run)
    table = per_episode if args.per_episode else aggregate(per_episode)
    with pd.option_context("display.max_rows", None, "display.max_columns", None,
                           "display.width", 200):  # fmt: skip
        print(table.to_string(index=False))
    print(f"\n{len(per_episode)} episodes from {len(run.paths)} run(s); "
          f"excluded {len(run.excluded)}")  # fmt: skip
    if args.out is not None:
        suffix = args.out.suffix.lower()
        if suffix == ".csv":
            table.to_csv(args.out, index=False)
        elif suffix == ".md":
            args.out.write_text(to_markdown(table), encoding="utf-8")
        else:
            parser.error("--out must end in .csv or .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
