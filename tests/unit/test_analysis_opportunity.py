"""analysis.opportunity: A/B/C/D/overhead on a small hand-computed episode, NaN handling,
aggregation, the CLI, and consistency checks on a real instrumented run."""

import math

import numpy as np
import pandas as pd
import pytest

from analysis import derive, opportunity
from analysis.load import Run, chunks_from_lines, load_run, spans_from_lines
from specrt.telemetry import semconv as sc
from tests.unit.analysis_helpers import build_run_dir, chunk_line, span_line, tool_delta_chunk

S = 1e9  # ns per second


def tool(name, start, end, span_id, parent, index, read_only):
    return span_line(
        f"execute_tool {name}", start, end, span_id, parent,
        {sc.GEN_AI_TOOL_NAME: name, sc.TOOL_CALL_INDEX: index, sc.TOOL_READ_ONLY: read_only,
         sc.TOOL_SIDE_EFFECTING: not read_only},
    )  # fmt: skip


def chat(start, end, ttft_end, decode_end, span_id, parent, tokens):
    attrs = {sc.GEN_AI_OPERATION_NAME: "chat"}
    for key, value in zip(
        (sc.GEN_AI_USAGE_INPUT_TOKENS, sc.LLM_CACHED_TOKENS, sc.GEN_AI_USAGE_OUTPUT_TOKENS),
        tokens,
        strict=True,
    ):
        if value is not None:
            attrs[key] = value
    return [
        span_line("chat m", start, end, span_id, parent, attrs, kind="CLIENT"),
        span_line(sc.SPAN_LLM_TTFT, start, ttft_end, span_id + "f", span_id),
        span_line(sc.SPAN_LLM_DECODE, ttft_end, decode_end, span_id + "d", span_id),
    ]


def hand_run(cached=(None, 90, 150), with_chunks=True):
    """Episode [0, 220] (times in ns), three turns:
    t0 [0, 98]:    ttft 0-10, decode 10-40; read-only call 0 [45, 65] (args closed at 20),
                   side-effecting call 1 [66, 96] (args closed at 35).
    t1 [98, 178]:  ttft 100-130, decode 130-140; read-only call 0 [145, 175] (args closed
                   at 140, the last chunk).
    t2 [178, 220]: ttft 180-200, decode 200-210; final answer.
    Input tokens 100, 150, 200; cached tokens per `cached`."""
    lines = [
        span_line(sc.SPAN_EPISODE, 0, 220, "root"),
        span_line(sc.SPAN_TURN, 0, 98, "t0", "root", {sc.TURN_INDEX: 0, sc.N_TOOL_CALLS: 2}),
        *chat(0, 42, 10, 40, "c0", "t0", (100, cached[0], 5)),
        tool("get_order", 45, 65, "x0", "t0", 0, True),
        tool("update_address", 66, 96, "x1", "t0", 1, False),
        span_line(sc.SPAN_TURN, 98, 178, "t1", "root", {sc.TURN_INDEX: 1, sc.N_TOOL_CALLS: 1}),
        *chat(100, 142, 130, 140, "c1", "t1", (150, cached[1], 5)),
        tool("get_shipment", 145, 175, "x2", "t1", 0, True),
        span_line(sc.SPAN_TURN, 178, 220, "t2", "root", {sc.TURN_INDEX: 2, sc.N_TOOL_CALLS: 0}),
        *chat(180, 212, 200, 210, "c2", "t2", (200, cached[2], 5)),
    ]
    chunks = [
        chunk_line(0, 0, 10, tool_delta_chunk((0, "get_order", "{"))),
        chunk_line(0, 1, 20, tool_delta_chunk((0, None, '"k": 1}'))),
        chunk_line(0, 2, 25, tool_delta_chunk((1, "update_address", '{"a"'))),
        chunk_line(0, 3, 35, tool_delta_chunk((1, None, ": 2}"))),
        chunk_line(0, 4, 40, {"choices": [], "usage": {"prompt_tokens": 100}}),
        chunk_line(1, 0, 130, tool_delta_chunk((0, "get_shipment", '{"k"'))),
        chunk_line(1, 1, 140, tool_delta_chunk((0, None, ": 3}"))),
        chunk_line(2, 0, 200, tool_delta_chunk(content="done")),
    ]
    episodes = pd.DataFrame(
        [{"run_id": "r", "episode_key": "e1", "arm": "serial", "workload": "w",
          "latency_profile": "p", "latency_scale": 1.0, "success": True}]
    )  # fmt: skip
    return Run(
        episodes=episodes,
        spans=spans_from_lines(lines, run_id="r"),
        chunks=chunks_from_lines(chunks if with_chunks else [], run_id="r"),
        vllm_metrics=pd.DataFrame(),
    )


def test_each_opportunity_on_a_hand_computed_episode():
    row = opportunity.episode_opportunities(hand_run()).iloc[0]
    assert row["e2e_s"] == pytest.approx(220 / S)
    # A: read-only only: t0 call 0 min(20, 40-20) + t1 call 0 min(30, 140-140).
    assert row["A_eager_s"] == pytest.approx(20 / S)
    # A, all calls: + t0 call 1 min(30, 40-35).
    assert row["A_eager_all_s"] == pytest.approx(25 / S)
    # D: t0 has two calls: (20 + 30) - 30.
    assert row["D_concurrency_s"] == pytest.approx(20 / S)
    # B: read-only tool time from t1 on, on the critical path: [145, 175].
    assert row["B_speculation_s"] == pytest.approx(30 / S)
    # C tokens: t1 min(100, 150) - 90 = 10; t2 min(150, 200) - 150 = 0.
    assert row["C_cache_tokens"] == 10
    # C TTFT gap vs t0 (10): t1 30 - 10, t2 20 - 10.
    assert row["C_ttft_gap_s"] == pytest.approx(30 / S)
    # Overhead: 220 - ttft (10+30+20) - decode (30+10+10) - tool (20+30+30).
    assert row["overhead_s"] == pytest.approx(30 / S)
    assert row["cp_llm_ttft_s"] + row["cp_llm_decode_s"] + row["cp_tool_s"] + row[
        "cp_client_overhead_s"
    ] == pytest.approx(row["e2e_s"])
    assert row["A_eager_share"] == pytest.approx(20 / 220)
    assert row["overhead_share"] == pytest.approx(30 / 220)


def test_per_turn_values():
    run = hand_run()
    stream = derive.scan_chunks(run.chunks)
    turns = opportunity.turn_opportunities(
        derive.turn_table(run.spans, stream), derive.tool_table(run.spans, stream)
    )
    assert list(turns["A_ns"]) == [20, 0, 0]
    assert list(turns["A_all_ns"]) == [25, 0, 0]
    assert list(turns["D_ns"]) == [20, 0, 0]
    assert math.isnan(turns["C_tokens"].iloc[0])  # no previous prompt
    assert list(turns["C_tokens"].iloc[1:]) == [10, 0]
    assert list(turns["present_tokens"].iloc[1:]) == [100, 150]
    assert list(turns["C_ttft_ns"].iloc[1:]) == [20, 10]


def test_unreported_cached_tokens_give_nan_not_zero():
    row = opportunity.episode_opportunities(hand_run(cached=(None, 90, None))).iloc[0]
    assert math.isnan(row["C_cache_tokens"])
    assert row["C_ttft_gap_s"] == pytest.approx(30 / S)  # TTFT is still known
    # Cached tokens of turn 0 are never used (no previous prompt).
    row = opportunity.episode_opportunities(hand_run(cached=(None, 160, 150))).iloc[0]
    assert row["C_cache_tokens"] == 0  # more cached than shared: floored at 0


def test_missing_chunks_make_a_unknown_but_not_d():
    row = opportunity.episode_opportunities(hand_run(with_chunks=False)).iloc[0]
    assert math.isnan(row["A_eager_s"]) and math.isnan(row["A_eager_all_s"])
    assert row["D_concurrency_s"] == pytest.approx(20 / S)
    assert row["B_speculation_s"] == pytest.approx(30 / S)


def test_one_turn_episode_has_zero_cache_opportunity():
    run = hand_run()
    keep = run.spans["turn_index"].isna() | (run.spans["turn_index"] == 2)
    spans = run.spans[keep].copy()
    spans["turn_index"] = spans["turn_index"].where(spans["turn_index"].isna(), 0)
    spans.loc[spans["span_type"] == "turn", "attributes"] = [{sc.TURN_INDEX: 0}]
    one = Run(run.episodes, spans, run.chunks.iloc[0:0], pd.DataFrame())
    row = opportunity.episode_opportunities(one).iloc[0]
    assert row["C_cache_tokens"] == 0 and row["C_ttft_gap_s"] == 0
    assert row["A_eager_s"] == 0 and row["D_concurrency_s"] == 0 and row["B_speculation_s"] == 0


def test_aggregate_statistics_and_pooled_shares():
    nan = float("nan")
    per_episode = pd.DataFrame(
        {
            "arm": ["a", "a", "a", "b"],
            "latency_profile": ["p"] * 4,
            "e2e_s": [1.0, 2.0, 3.0, 10.0],
            "A_eager_s": [0.1, 0.2, nan, 1.0],
            "A_eager_all_s": [0.1, 0.2, 0.3, 1.0],
            "D_concurrency_s": [0.0, 0.0, 0.0, 0.0],
            "C_cache_tokens": [10.0, nan, 30.0, 5.0],
            "C_ttft_gap_s": [0.0] * 4,
            "B_speculation_s": [0.0] * 4,
            "overhead_s": [0.5, 0.5, 0.5, 0.5],
        }
    )
    table = opportunity.aggregate(per_episode, by=("arm", "latency_profile", "absent"))
    assert list(table.columns[:2]) == ["arm", "latency_profile"]
    a = table[(table["arm"] == "a")].set_index("metric")
    assert a.loc["A_eager_s", "n"] == 2
    assert a.loc["A_eager_s", "median"] == pytest.approx(0.15)
    assert a.loc["A_eager_s", "mean"] == pytest.approx(0.15)
    assert a.loc["A_eager_s", "p95"] == pytest.approx(np.percentile([0.1, 0.2], 95))
    assert a.loc["A_eager_s", "share_of_e2e"] == pytest.approx(0.3 / 3.0)  # known rows only
    assert a.loc["A_eager_all_s", "share_of_e2e"] == pytest.approx(0.6 / 6.0)
    assert a.loc["e2e_s", "share_of_e2e"] == pytest.approx(1.0)
    assert a.loc["C_cache_tokens", "unit"] == "tokens"
    assert a.loc["C_cache_tokens", "n"] == 2
    assert math.isnan(a.loc["C_cache_tokens", "share_of_e2e"])
    b = table[(table["arm"] == "b")].set_index("metric")
    assert b.loc["overhead_s", "p95"] == pytest.approx(0.5)
    assert len(table) == 2 * len(opportunity.METRICS)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return build_run_dir(tmp_path_factory.mktemp("runs") / "run-a")


def test_real_run_bounds_are_consistent(run_dir):
    run = load_run(run_dir)
    table = opportunity.episode_opportunities(run).set_index("episode_key")
    assert len(table) == len(run.episodes)
    stream = derive.scan_chunks(run.chunks)
    tools = derive.tool_table(run.spans, stream)
    for key, calls in tools.groupby("episode_key"):
        row = table.loc[key]
        total_tool_s = calls["duration_ns"].sum() / S
        assert 0 <= row["A_eager_s"] <= row["A_eager_all_s"] <= total_tool_s + 1e-12
        # The fake model closes every call's arguments before the stream ends.
        assert row["A_eager_all_s"] > 0
        d = sum(c["duration_ns"].sum() - c["duration_ns"].max()
                for _, c in calls.groupby("turn_index") if len(c) >= 2)  # fmt: skip
        assert row["D_concurrency_s"] == pytest.approx(d / S)
        ro_later = calls[calls["read_only"] & (calls["turn_index"] >= 1)]
        assert row["B_speculation_s"] == pytest.approx(ro_later["duration_ns"].sum() / S)
    unreported = table["C_cache_tokens"].isna()
    assert unreported.sum() == 1  # the episode whose model did not report cached tokens
    assert (table.loc[~unreported, "C_cache_tokens"] >= 0).all()


def test_cli_prints_and_writes_tables(run_dir, tmp_path, capsys):
    md, csv = tmp_path / "table.md", tmp_path / "table.csv"
    assert opportunity.main([str(run_dir), "--out", str(md)]) == 0
    printed = capsys.readouterr().out
    for name, _ in opportunity.METRICS:
        assert name in printed
    text = md.read_text(encoding="utf-8")
    assert text.startswith("| arm | workload | latency_profile | latency_scale | metric |")
    assert len(text.splitlines()) == 2 + len(opportunity.METRICS)
    assert opportunity.main([str(run_dir), "--per-episode", "--out", str(csv)]) == 0
    per_episode = pd.read_csv(csv)
    assert len(per_episode) == len(load_run(run_dir).episodes)
    with pytest.raises(SystemExit):
        opportunity.main([str(run_dir), "--out", str(tmp_path / "table.txt")])
