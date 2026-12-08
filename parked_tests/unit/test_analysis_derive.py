"""analysis.derive: stream events on hand-built chunk sequences, the critical-path sweep
on hand-built timelines, and the end-to-end check on a real instrumented run (phases.md
"How to verify" check 2: categories sum to E2E within 1%)."""

import math

import pytest

from analysis import derive
from analysis.load import chunks_from_lines, load_run, spans_from_lines
from specrt.telemetry import semconv as sc
from tests.unit.analysis_helpers import build_run_dir, chunk_line, span_line, tool_delta_chunk


def records(*raws):
    """(chunk_index, t_ns, raw) with t_ns = 10 * chunk_index."""
    return [(i, 10 * i, raw) for i, raw in enumerate(raws)]


# --- stream events ----------------------------------------------------------------------


def test_args_closed_with_interleaved_indices_and_mid_token_splits():
    turn = derive.scan_turn(
        records(
            {"choices": [{"index": 0, "delta": {"role": "assistant"}}]},  # 0: role only
            tool_delta_chunk((0, "get_order", "")),  # 1: name of call 0
            tool_delta_chunk((0, None, '{"order_')),  # 2: split inside a key
            tool_delta_chunk((1, "list_", '{"q"')),  # 3: name of 1 starts, args start
            tool_delta_chunk((0, None, 'id": "OR')),  # 4: split inside a value
            tool_delta_chunk((1, "orders", ': "x"')),  # 5: name continues
            tool_delta_chunk((0, None, 'D-1"}')),  # 6: call 0 closes
            tool_delta_chunk((1, None, "}")),  # 7: call 1 closes
            {"choices": [], "usage": {"prompt_tokens": 1}},  # 8: usage only
        )
    )
    assert (turn.first_token_chunk, turn.first_token_t_ns) == (1, 10)
    assert (turn.n_chunks, turn.last_chunk_t_ns) == (9, 80)
    first, second = turn.calls[0], turn.calls[1]
    assert (first.name, first.name_seen_chunk, first.name_seen_t_ns) == ("get_order", 1, 10)
    assert (first.args_closed_chunk, first.args_closed_t_ns) == (6, 60)
    assert first.arguments == '{"order_id": "ORD-1"}'
    assert (second.name, second.name_seen_chunk) == ("list_orders", 3)
    assert (second.args_closed_chunk, second.arguments) == (7, '{"q": "x"}')


def test_args_closed_with_whitespace_nesting_and_braces_inside_strings():
    turn = derive.scan_turn(
        records(
            tool_delta_chunk((0, "search_kb", "  ")),  # whitespace only: not closed
            tool_delta_chunk((0, None, '{"q": "a } b {", ')),  # braces inside a string
            tool_delta_chunk((0, None, '"f": {"x": [1, {"y": "\\"}"}]')),  # escaped quote
            tool_delta_chunk((0, None, "}")),  # closes the nested object only
            tool_delta_chunk((0, None, " }")),  # closes the outer object
            tool_delta_chunk((0, None, "\n")),  # trailing whitespace after closure
        )
    )
    call = turn.calls[0]
    assert call.args_closed_chunk == 4
    assert call.n_arg_fragments == 6
    assert derive.closes_arguments(call.arguments)


def test_args_that_never_close_and_non_objects():
    turn = derive.scan_turn(
        records(
            tool_delta_chunk((0, "f", "1")),  # parses as JSON, but not an object
            tool_delta_chunk((0, None, "0")),
            tool_delta_chunk((1, "g", '{"a": 1')),  # never closed
        )
    )
    assert turn.calls[0].args_closed_chunk is None
    assert turn.calls[1].args_closed_chunk is None
    assert turn.calls[1].name_seen_chunk == 2
    assert not derive.closes_arguments("[1]")


def test_first_token_can_be_content_and_order_follows_chunk_index():
    turn = derive.scan_turn(
        [
            (2, 30, tool_delta_chunk(content="hi")),
            (0, 5, {"choices": [{"index": 0, "delta": {"content": ""}}]}),  # empty content
            (1, 20, {"choices": [{"index": 0, "delta": {"role": "assistant"}}]}),
        ]
    )
    assert (turn.first_token_chunk, turn.first_token_t_ns, turn.last_chunk_t_ns) == (2, 30, 30)
    assert turn.calls == {}


def test_scan_chunks_frames():
    frame = chunks_from_lines(
        [
            chunk_line(0, 0, 100, tool_delta_chunk((0, "f", '{"a":'))),
            chunk_line(0, 1, 110, tool_delta_chunk((0, None, "1}"))),
            chunk_line(1, 0, 300, tool_delta_chunk(content="done")),
        ],
        run_id="r",
    )
    events = derive.scan_chunks(frame)
    assert list(events.turns["turn_index"]) == [0, 1]
    assert list(events.turns["first_token_t_ns"]) == [100.0, 300.0]
    call = events.calls.iloc[0]
    assert (call["index"], call["tool_name"], call["args_closed_t_ns"]) == (0, "f", 110.0)
    assert bool(call["arguments_valid"])
    empty = derive.scan_chunks(chunks_from_lines([]))
    assert empty.turns.empty and empty.calls.empty


# --- intervals and the critical path ----------------------------------------------------


def test_interval_helpers():
    assert derive.merge_intervals([(5, 9), (0, 3), (2, 4), (9, 10), (7, 7)]) == [(0, 4), (5, 10)]
    assert derive.merge_intervals([(0, 10)], window=(3, 5)) == [(3, 5)]
    assert derive.union_length([(0, 4), (2, 6), (10, 11)]) == 7
    assert derive.intersection_length([(0, 10)], [(2, 3), (5, 20)]) == 6
    assert derive.complement([(2, 3), (5, 8)], (0, 10)) == [(0, 2), (3, 5), (8, 10)]
    assert derive.complement([], (0, 10)) == [(0, 10)]


def test_overlapped_time_counts_once_under_the_llm():
    segments = derive.attribute_critical_path(
        (0, 100),
        ttft=[(0, 10)],
        decode=[(10, 30), (25, 35)],  # overlapping decode intervals count once
        tool=[(5, 20), (28, 50), (45, 60)],  # overlaps ttft, decode and each other
    )
    assert segments == [
        (0, 10, "llm_ttft"),
        (10, 35, "llm_decode"),
        (35, 60, "tool"),
        (60, 100, "client_overhead"),
    ]
    totals = {c: sum(e - s for s, e, k in segments if k == c) for c in derive.CATEGORIES}
    assert totals == {"llm_ttft": 10, "llm_decode": 25, "tool": 25, "client_overhead": 40}
    assert sum(totals.values()) == 100


def test_ttft_beats_decode_and_intervals_are_clipped_to_the_window():
    segments = derive.attribute_critical_path(
        (10, 50), ttft=[(0, 20), (30, 35)], decode=[(15, 40)], tool=[(38, 90)]
    )
    assert segments == [
        (10, 20, "llm_ttft"),
        (20, 30, "llm_decode"),
        (30, 35, "llm_ttft"),
        (35, 40, "llm_decode"),
        (40, 50, "tool"),
    ]
    assert derive.attribute_critical_path((5, 5), [], [], []) == []
    with pytest.raises(ValueError):
        derive.attribute_critical_path((5, 4), [], [], [])


def hand_spans():
    """One episode [0, 200]: turn 0 [0, 120] with chat [10, 60] (ttft 10-25, decode
    25-60) and two tools [62, 90] and [85, 110] (overlapping, as in a later phase);
    turn 1 [120, 200] with chat [125, 180] (ttft 125-150, decode 150-178)."""
    return spans_from_lines(
        [
            span_line(sc.SPAN_EPISODE, 0, 200, "root"),
            span_line(sc.SPAN_TURN, 0, 120, "t0", "root", {sc.TURN_INDEX: 0}),
            span_line("chat m", 10, 60, "c0", "t0", kind="CLIENT"),
            span_line(sc.SPAN_LLM_TTFT, 10, 25, "f0", "c0"),
            span_line(sc.SPAN_LLM_DECODE, 25, 60, "d0", "c0"),
            span_line("execute_tool a", 62, 90, "x0", "t0"),
            span_line("execute_tool b", 85, 110, "x1", "t0"),
            span_line(sc.SPAN_TURN, 120, 200, "t1", "root", {sc.TURN_INDEX: 1}),
            span_line("chat m", 125, 180, "c1", "t1", kind="CLIENT"),
            span_line(sc.SPAN_LLM_TTFT, 125, 150, "f1", "c1"),
            span_line(sc.SPAN_LLM_DECODE, 150, 178, "d1", "c1"),
        ],
        run_id="r",
    )


def test_critical_path_and_gpu_idle_on_a_hand_built_episode():
    row = derive.critical_path(hand_spans()).iloc[0]
    assert row["e2e_ns"] == 200
    assert row["llm_ttft_ns"] == 15 + 25
    assert row["llm_decode_ns"] == 35 + 28
    assert row["tool_ns"] == 110 - 62  # the overlap of the two tools counts once
    assert row["client_overhead_ns"] == 200 - 40 - 63 - 48
    assert row["gpu_busy_ns"] == 50 + 55
    assert row["gpu_idle_ns"] == 200 - 105
    assert math.isclose(row["gpu_idle_frac"], 95 / 200)
    assert derive.check_sums(derive.critical_path(hand_spans())).all()

    segments = derive.critical_path_segments(hand_spans())
    assert segments["start_ns"].iloc[0] == 0 and segments["end_ns"].iloc[-1] == 200
    assert (
        segments["start_ns"].iloc[1:].to_numpy() == segments["end_ns"].iloc[:-1].to_numpy()
    ).all()
    idle = derive.gpu_idle_segments(hand_spans())
    assert list(zip(idle["start_ns"], idle["end_ns"], strict=True)) == [
        (0, 10), (60, 125), (180, 200),
    ]  # fmt: skip


def test_episode_without_a_single_root_is_skipped_with_a_warning():
    spans = hand_spans()
    spans = spans[spans["span_type"] != "episode"]
    with pytest.warns(RuntimeWarning, match="root spans"):
        assert derive.critical_path(spans).empty


def test_turn_and_tool_tables_on_hand_built_spans():
    turns = derive.turn_table(hand_spans())
    first = turns.iloc[0]
    assert (first["chat_start_ns"], first["decode_end_ns"]) == (10, 60)
    assert (first["tool_start_ns"], first["tool_end_ns"]) == (62, 110)
    assert (first["tool_sum_ns"], first["tool_max_ns"], first["n_tool_calls"]) == (53, 28, 2)
    assert math.isnan(first["input_tokens"]) and math.isnan(first["cached_tokens"])
    assert not first["has_chunks"]
    assert turns.iloc[1]["tool_sum_ns"] == 0
    tools = derive.tool_table(hand_spans())
    assert list(tools["duration_ns"]) == [28, 25]
    assert list(tools["decode_end_ns"]) == [60, 60]
    assert not tools["read_only"].any()  # attribute absent: worst case


# --- end to end on a real instrumented run ----------------------------------------------


@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    return load_run(build_run_dir(tmp_path_factory.mktemp("runs") / "run-a"))


def test_categories_sum_to_e2e_on_a_real_run(real_run):
    critical = derive.critical_path(real_run.spans)
    assert len(critical) == len(real_run.episodes)
    total = critical[[f"{c}_ns" for c in derive.CATEGORIES]].sum(axis=1)
    assert (total == critical["e2e_ns"]).all()  # exact, so within 1% (check 2)
    assert derive.check_sums(critical).all()
    assert (critical["e2e_ns"] > 0).all()
    for category in derive.CATEGORIES:
        assert (critical[f"{category}_ns"] > 0).all(), category
    assert ((critical["gpu_idle_frac"] > 0) & (critical["gpu_idle_frac"] < 1)).all()
    # Root duration is what the runner reports as e2e_s.
    e2e_s = real_run.episodes.set_index("episode_key")["e2e_s"]
    for _, row in critical.iterrows():
        assert math.isclose(row["e2e_ns"] / 1e9, e2e_s[row["episode_key"]], rel_tol=1e-9)


def test_serial_run_tool_time_is_the_sum_of_tool_spans(real_run):
    critical = derive.critical_path(real_run.spans).set_index("episode_key")
    tools = derive.tool_table(real_run.spans, derive.scan_chunks(real_run.chunks))
    per_episode = tools.groupby("episode_key")["duration_ns"].sum()
    for key, total in per_episode.items():
        assert critical.loc[key, "tool_ns"] == total


def test_stream_events_line_up_with_spans_on_a_real_run(real_run):
    stream = derive.scan_chunks(real_run.chunks)
    turns = derive.turn_table(real_run.spans, stream)
    assert turns["has_chunks"].all()
    # The tracing layer ends llm.ttft at the same first-token chunk.
    assert (turns["first_token_t_ns"] == turns["ttft_end_ns"]).all()
    tools = derive.tool_table(real_run.spans, stream)
    n_calls = real_run.episodes["n_tool_calls"].sum()
    assert len(tools) == n_calls
    assert tools["args_closed_t_ns"].notna().all()
    assert (tools["name_seen_t_ns"] <= tools["args_closed_t_ns"]).all()
    # Arguments are streamed in fragments followed by more chunks: they close before
    # decode ends, and before the call starts (serial loop: after the stream).
    assert (tools["args_closed_t_ns"] < tools["decode_end_ns"]).all()
    assert (tools["decode_end_ns"] <= tools["t_start_ns"]).all()
    calls = stream.calls.set_index(["episode_key", "turn_index", "index"])
    for _, tool in tools.iterrows():
        call = calls.loc[(tool["episode_key"], tool["turn_index"], int(tool["call_index"]))]
        assert call["tool_name"] == tool["tool_name"] and call["call_id"] == tool["call_id"]
    assert set(turns["input_tokens"].dropna()) and (turns["input_tokens"] > 0).all()
    # The fake model omits cached tokens in one episode: NaN there, never 0.
    unreported = turns.groupby("episode_key")["cached_tokens"].apply(lambda s: s.isna().all())
    assert unreported.sum() == 1
