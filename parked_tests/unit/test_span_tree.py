"""Phase 1 checks 1 and 2 (span completeness, timing consistency) on a run recorded by
the benchmark runner with the oracle backend, plus the parts of check 5 that need no
vLLM. Files are read as plain JSONL. Critical-path-sums-to-E2E belongs to analysis/.
"""

import asyncio
import json
from collections import defaultdict

import pytest

from bench import runner as R
from specrt.provenance import REPO_ROOT
from specrt.telemetry import MetricsSnapshot, episode_metrics
from specrt.telemetry.vllm_metrics import snapshot_from_text

TOLERANCE_NS = 1_000_000  # 1 ms
FIXTURES = REPO_ROOT / "tests" / "fixtures"


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@pytest.fixture(scope="module")
def recorded_run(tmp_path_factory):
    config = R.parse_config(
        {
            "run": {"name": "spans", "warmup_episodes": 1, "record_cassettes": True},
            "backend": {"kind": "oracle", "oracle": {"ttft_ms": 2, "chunk_delay_ms": 0}},
            "workload": {"data_seed": 0, "tasks": {"per_template": 2}},
            "latency_profiles": [{"name": "small", "scale": 0.05}],
        },
        env={},
    )
    run_dir = tmp_path_factory.mktemp("span_tree") / "run"
    runner = R.BenchRunner(
        config, run_dir, run_id="spans", install_signal_handlers=False, echo=lambda t: None
    )
    assert asyncio.run(runner.run()) == R.EXIT_OK
    episodes = read(run_dir / "episodes.jsonl")
    spans = defaultdict(list)
    for line in read(run_dir / "spans.jsonl"):
        spans[line["episode_key"]].append(line)
    return episodes, spans, read(run_dir / "vllm_metrics.jsonl")


def children(spans, parent, name_prefix=None):
    found = [s for s in spans if s["parent_span_id"] == parent["span_id"]]
    if name_prefix is not None:
        found = [s for s in found if s["name"].startswith(name_prefix)]
    return sorted(found, key=lambda s: s["t_start_ns"])


def test_run_has_completed_episodes_with_multi_call_turns(recorded_run):
    episodes, spans, _ = recorded_run
    assert len(episodes) == 13 and sum(e["warmup"] for e in episodes) == 1
    assert set(spans) == {e["episode_key"] for e in episodes}
    assert any(len(t["tools"]) >= 2 for e in episodes for t in e["turns"])


def test_span_completeness(recorded_run):
    """Check 1: one root, n_turns turns, one chat per turn, one execute_tool per call,
    no orphans; plus one trace per episode and the key on every line."""
    episodes, spans, _ = recorded_run
    for episode in episodes:
        lines = spans[episode["episode_key"]]
        by_id = {s["span_id"]: s for s in lines}
        assert len(by_id) == len(lines), "duplicate span ids"
        assert len({s["trace_id"] for s in lines}) == 1
        assert all(s["episode_key"] == episode["episode_key"] for s in lines)
        orphans = [s for s in lines if s["parent_span_id"] not in (None, *by_id)]
        assert orphans == []

        (root,) = [s for s in lines if s["parent_span_id"] is None]
        assert root["name"] == "agent.episode" and root["kind"] == "INTERNAL"
        assert root["attributes"]["specrt.n_turns"] == episode["n_turns"]
        assert root["attributes"]["specrt.n_tool_calls"] == episode["n_tool_calls"]
        assert root["attributes"]["specrt.success"] is episode["success"]
        assert root["attributes"]["specrt.warmup"] is episode["warmup"]
        assert root["attributes"]["specrt.e2e_s"] == episode["e2e_s"]

        turns = children(lines, root)
        assert [t["name"] for t in turns] == ["agent.turn"] * episode["n_turns"]
        tool_spans = [s for s in lines if s["name"].startswith("execute_tool ")]
        assert len(tool_spans) == episode["n_tool_calls"]
        for turn, record in zip(turns, episode["turns"], strict=True):
            assert turn["attributes"]["specrt.turn_index"] == record["index"]
            (chat,) = children(lines, turn, "chat ")
            assert chat["kind"] == "CLIENT"
            assert [s["name"] for s in children(lines, chat)] == ["llm.ttft", "llm.decode"]
            tools = children(lines, turn, "execute_tool ")
            assert [t["attributes"]["gen_ai.tool.name"] for t in tools] == [
                name for name, _ in record["tools"]
            ]
            assert turn["attributes"]["specrt.n_tool_calls"] == len(tools)
            assert len(children(lines, turn, "agent.context_build")) == 1
            assert len(children(lines, turn, "agent.append")) == 1


def test_children_lie_within_their_parents(recorded_run):
    """Check 2a: tolerance 1 ms."""
    _, spans, _ = recorded_run
    for lines in spans.values():
        by_id = {s["span_id"]: s for s in lines}
        for span in lines:
            assert span["t_start_ns"] <= span["t_end_ns"]
            parent = by_id.get(span["parent_span_id"])
            if parent is None:
                assert span["t_start_ns"] == 0  # the root starts at the episode origin
                continue
            assert span["t_start_ns"] >= parent["t_start_ns"] - TOLERANCE_NS, span["name"]
            assert span["t_end_ns"] <= parent["t_end_ns"] + TOLERANCE_NS, span["name"]


def test_serial_tool_spans_do_not_overlap(recorded_run):
    """Check 2b: tools run one at a time, after the turn's chat span has closed."""
    _, spans, _ = recorded_run
    checked = 0
    for lines in spans.values():
        for turn in (s for s in lines if s["name"] == "agent.turn"):
            (chat,) = children(lines, turn, "chat ")
            previous_end = chat["t_end_ns"]
            for tool in children(lines, turn, "execute_tool "):
                assert tool["t_start_ns"] >= previous_end
                previous_end = tool["t_end_ns"]
                checked += 1
    assert checked > 0


def test_timestamps_are_relative_and_consistent_with_unix_times(recorded_run):
    episodes, spans, _ = recorded_run
    origins = {e["episode_key"]: e["wall_origin_ns"] for e in episodes}
    for key, lines in spans.items():
        for span in lines:
            assert span["start_unix_ns"] - origins[key] == span["t_start_ns"]
            assert span["end_unix_ns"] - origins[key] == span["t_end_ns"]


def test_metrics_lines_have_the_adr_shape_without_a_server(recorded_run):
    """Check 5, offline part: one line per episode; no server, so never valid."""
    episodes, _, metrics = recorded_run
    assert [m["episode_key"] for m in metrics] == [e["episode_key"] for e in episodes]
    keys = {"episode_key", "before", "after", "delta", "valid_for_episode", "error"}
    assert all(set(m) == keys and m["valid_for_episode"] is False for m in metrics)


def test_valid_for_episode_needs_concurrency_one_and_a_delta():
    before = snapshot_from_text((FIXTURES / "vllm_0.10.2_metrics_before.txt").read_text("utf-8"))
    after = snapshot_from_text((FIXTURES / "vllm_0.10.2_metrics_after.txt").read_text("utf-8"))
    one = episode_metrics(before, after, concurrency=1)
    assert one.valid_for_episode is True and one.delta is not None
    assert one.delta["vllm:prefix_cache_hits_total"] <= one.delta["vllm:prefix_cache_queries_total"]
    assert episode_metrics(before, after, concurrency=2).valid_for_episode is False
    assert episode_metrics(before, None, concurrency=1).valid_for_episode is False
    reset = MetricsSnapshot({k: 0.0 for k in after.values}, t_unix_ns=1)
    assert episode_metrics(after, reset, concurrency=1).valid_for_episode is False
