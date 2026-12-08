"""analysis.load: completed-key filtering, warmup exclusion, retried keys, torn lines,
multi-run concatenation. Run directories come from real instrumented fake-model episodes."""

import json
import shutil
import warnings

import pandas as pd
import pytest

from analysis.load import load_run, load_runs, read_jsonl, span_type_of, spans_from_lines
from specrt.telemetry import semconv as sc
from tests.unit.analysis_helpers import (
    EpisodePlan,
    build_run_dir,
    default_plans,
    episode_key,
    span_line,
)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return build_run_dir(tmp_path_factory.mktemp("runs") / "run-a")


def raw_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def expected_keys(run_id="run-a"):
    plans = default_plans()
    return {episode_key(run_id, p) for p in plans if p.complete and not p.warmup}


def test_keeps_only_completed_non_warmup_episodes(run_dir):
    run = load_run(run_dir)
    keys = expected_keys()
    assert set(run.episodes["episode_key"]) == keys
    assert len(run.episodes) == len(keys)
    for frame in (run.spans, run.chunks, run.vllm_metrics):
        assert set(frame["episode_key"]) == keys
        assert (frame["run_id"] == "run-a").all()
    # The raw files do contain the warmup and the incomplete episode.
    raw = {line["episode_key"] for line in raw_lines(run_dir / "spans.jsonl")}
    plans = default_plans()
    warmup = {episode_key("run-a", p) for p in plans if p.warmup}
    incomplete = {episode_key("run-a", p) for p in plans if not p.complete}
    assert warmup | incomplete <= raw
    excluded = dict(zip(run.excluded["episode_key"], run.excluded["reason"], strict=True))
    assert excluded == {
        **dict.fromkeys(warmup, "warmup"),
        **dict.fromkeys(incomplete, "incomplete"),
    }
    assert run.bad_lines == []


def test_include_warmup_keeps_warmup_episodes(run_dir):
    run = load_run(run_dir, include_warmup=True)
    assert run.episodes["warmup"].sum() == 1
    assert len(run.episodes) == len(expected_keys()) + 1


def test_retried_key_keeps_only_the_completed_attempt(run_dir):
    run = load_run(run_dir)
    retried = next(p for p in default_plans() if p.retried)
    key = episode_key("run-a", retried)
    raw_roots = [line for line in raw_lines(run_dir / "spans.jsonl")
                 if line["episode_key"] == key and line["name"] == sc.SPAN_EPISODE]  # fmt: skip
    assert len(raw_roots) == 2  # one abandoned (ERROR) attempt, one completed
    spans = run.spans[run.spans["episode_key"] == key]
    assert spans["trace_id"].nunique() == 1
    root = spans[spans["span_type"] == "episode"].iloc[0]
    summary = run.episodes.set_index("episode_key").loc[key]
    assert root["start_unix_ns"] == summary["wall_origin_ns"]
    assert root["status"] != "ERROR"
    assert (spans["span_type"] == "turn").sum() == summary["n_turns"]

    chunks = run.chunks[run.chunks["episode_key"] == key]
    raw_chunks = [c for c in raw_lines(run_dir / "chunks.jsonl") if c["episode_key"] == key]
    assert len(chunks) == len(raw_chunks) // 2
    order = list(zip(chunks["turn_index"], chunks["chunk_index"], strict=True))
    assert order == sorted(set(order))
    # The kept chunks are the second (completed) attempt's.
    assert list(chunks["t_ns"]) == [c["t_ns"] for c in raw_chunks[len(raw_chunks) // 2 :]]


def test_span_frame_columns(run_dir):
    run = load_run(run_dir)
    spans = run.spans
    assert {"episode", "turn", "context_build", "chat", "llm_ttft", "llm_decode",
            "execute_tool", "append"} == set(spans["span_type"])  # fmt: skip
    assert spans.loc[spans["span_type"] == "episode", "turn_index"].isna().all()
    inner = spans[spans["span_type"] != "episode"]
    assert inner["turn_index"].notna().all()
    # llm.ttft sits two levels below its turn and inherits its index.
    by_id = spans.set_index("span_id")
    for _, row in spans[spans["span_type"] == "llm_ttft"].iterrows():
        chat = by_id.loc[row["parent_span_id"]]
        turn = by_id.loc[chat["parent_span_id"]]
        assert row["turn_index"] == turn["attributes"][sc.TURN_INDEX]
    assert isinstance(spans["attributes"].iloc[0], dict)
    assert isinstance(run.chunks["raw"].iloc[0], dict)


def test_vllm_metrics_and_run_files(run_dir):
    run = load_run(run_dir)
    assert "delta.vllm:prompt_tokens_total" in run.vllm_metrics.columns
    assert run.vllm_metrics["valid_for_episode"].all()
    assert run.configs == {"run-a": {"run_id": "run-a", "arm": "serial"}}
    assert run.envs["run-a"]["source"] == {"synthetic": True}
    assert run.run_ids == ["run-a"]


def test_torn_final_lines_are_skipped_silently(run_dir, tmp_path):
    copy = shutil.copytree(run_dir, tmp_path / "run-a")
    for name in ("episodes.jsonl", "spans.jsonl", "chunks.jsonl", "vllm_metrics.jsonl"):
        with (copy / name).open("ab") as file:
            file.write(b'{"episode_key": "torn", "na')  # killed mid-write: no newline
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run = load_run(copy)
    reference = load_run(run_dir)
    assert len(run.episodes) == len(reference.episodes)
    assert len(run.spans) == len(reference.spans)
    assert len(run.chunks) == len(reference.chunks)
    assert len(run.bad_lines) == 4
    assert all(b.final for b in run.bad_lines)


def test_damaged_line_mid_file_warns_and_is_skipped(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_bytes(b'{"a": 1}\n{"a": \n[1, 2]\n{"a": 3}\n')
    bad = []
    with pytest.warns(RuntimeWarning, match="skipped damaged line"):
        rows = read_jsonl(path, bad)
    assert rows == [{"a": 1}, {"a": 3}]
    assert [(b.line_no, b.final) for b in bad] == [(2, False), (3, False)]
    assert read_jsonl(tmp_path / "missing.jsonl") == []


def test_duplicate_summary_lines_raise(run_dir, tmp_path):
    copy = shutil.copytree(run_dir, tmp_path / "run-a")
    first = (copy / "episodes.jsonl").read_text(encoding="utf-8").splitlines()[0]
    with (copy / "episodes.jsonl").open("a", encoding="utf-8", newline="\n") as file:
        file.write(first + "\n")
    with pytest.raises(ValueError, match="duplicate episode_key"):
        load_run(copy)


def test_multi_run_concatenation(run_dir, tmp_path):
    plans = [EpisodePlan(default_plans()[1].task)]
    other = build_run_dir(tmp_path / "run-b", run_id="run-b", plans=plans, arm="other")
    run = load_runs([run_dir, other])
    assert run.run_ids == ["run-a", "run-b"]
    assert run.episodes.groupby("run_id").size().to_dict() == {
        "run-a": len(expected_keys()),
        "run-b": 1,
    }
    for frame in (run.spans, run.chunks, run.vllm_metrics):
        assert set(frame["run_id"]) == {"run-a", "run-b"}
    assert set(run.episodes.loc[run.episodes["run_id"] == "run-b", "arm"]) == {"other"}
    assert set(run.configs) == {"run-a", "run-b"}
    with pytest.raises(ValueError, match="appears in"):
        load_runs([run_dir, run_dir])


def test_run_without_files_loads_empty(tmp_path):
    run = load_run(tmp_path)
    assert run.episodes.empty and run.spans.empty and run.chunks.empty
    assert run.run_ids == [tmp_path.name]
    assert run.configs == {tmp_path.name: None}


def test_span_types_and_hand_built_frames():
    assert span_type_of("chat Qwen/Qwen3-4B") == "chat"
    assert span_type_of("weird", {sc.GEN_AI_OPERATION_NAME: "chat"}) == "chat"
    assert span_type_of("execute_tool get_order") == "execute_tool"
    assert span_type_of("speculate get_order") == "speculate"
    assert span_type_of("something") == "other"
    frame = spans_from_lines(
        [
            span_line(sc.SPAN_EPISODE, 0, 100, "root"),
            span_line(sc.SPAN_TURN, 0, 50, "turn", "root", {sc.TURN_INDEX: 3}),
            span_line("chat m", 1, 40, "chat", "turn"),
            span_line(sc.SPAN_LLM_TTFT, 1, 10, "ttft", "chat"),
            span_line("orphan", 1, 2, "o", "missing-parent"),
        ],
        run_id="r",
    )
    assert list(frame["turn_index"].astype("object").where(frame["turn_index"].notna(), None)) == [
        None, 3, 3, 3, None,
    ]  # fmt: skip
    assert frame["t_start_ns"].dtype == pd.Int64Dtype()
