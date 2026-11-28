"""Phase 1 check 4 (resumability), with the runner as a real subprocess.

A 30-episode oracle run is killed twice mid-episode (SIGKILL on POSIX; Popen.kill() is
TerminateProcess on Windows, which is just as abrupt), then resumed to completion:
exactly 30 summary lines, no duplicate keys, and every other file holds only completed
episodes. The deadline path (exit 3) runs everywhere; SIGTERM only on POSIX.
Files are read as plain JSONL.
"""

import json
import signal
import subprocess
import sys
import time
from collections import Counter

import pytest
import yaml

from bench import runner as R
from specrt.provenance import REPO_ROOT, tree_sha256

SRC_SHA = tree_sha256(REPO_ROOT / "src")


def write_config(tmp_path, *, per_template, tool_ms, grace_s=20.0, estimate_s=0.2):
    data = {
        "run": {
            "name": "resume",
            "repeats": 1,
            "warmup_episodes": 0,
            "initial_episode_estimate_s": estimate_s,
            "sigterm_grace_s": grace_s,
        },
        "backend": {"kind": "oracle"},
        "workload": {"data_seed": 0, "tasks": {"per_template": per_template}},
        # Every call sleeps tool_ms, so an episode (2-6 calls) cannot finish instantly.
        "latency_profiles": [
            {"name": "const", "overrides": {"*": {"kind": "const", "ms": tool_ms}}}
        ],
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def start(config_path, results, run_id, *extra):
    log = (results / f"{run_id}.{time.time_ns()}.out").open("wb")
    command = [sys.executable, "-m", "bench.runner", "--config", str(config_path),
               "--results-dir", str(results), "--run-id", run_id, *extra]  # fmt: skip
    proc = subprocess.Popen(command, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)
    log.close()
    return proc


def jsonl(path):
    """Complete lines only (a line being written right now may be torn)."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").split("\n")[:-1]:
        if line:
            rows.append(json.loads(line))
    return rows


def completed(run_dir):
    return [r["episode_key"] for r in jsonl(run_dir / "episodes.jsonl")]


def wait_mid_episode(proc, run_dir, min_completed, timeout_s=90.0):
    """Return the key of an episode that has started but not finished, once at least
    `min_completed` episodes are done. The caller kills immediately."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        assert proc.poll() is None, "runner exited before it could be killed"
        done = set(completed(run_dir))
        starts = [e for e in jsonl(run_dir / "runner_log.jsonl") if e["event"] == "episode_start"]
        if len(done) >= min_completed and starts and starts[-1]["episode_key"] not in done:
            return starts[-1]["episode_key"]
        time.sleep(0.005)
    raise AssertionError("timed out waiting for the runner")


def kill(proc):
    proc.kill()
    proc.wait(timeout=30)


def expected_keys(config_path):
    return {e.key for e in R.expand(R.load_config(config_path, env={}), SRC_SHA)}


def assert_clean_run(run_dir, keys):
    rows = jsonl(run_dir / "episodes.jsonl")
    assert len(rows) == len(keys)
    counts = Counter(r["episode_key"] for r in rows)
    assert set(counts) == keys and max(counts.values()) == 1
    assert all(r["success"] for r in rows)
    # What analysis would load: every file holds exactly the completed episodes.
    roots = Counter(
        s["episode_key"] for s in jsonl(run_dir / "spans.jsonl") if s["name"] == "agent.episode"
    )
    assert set(roots) == keys and max(roots.values()) == 1
    assert {s["episode_key"] for s in jsonl(run_dir / "spans.jsonl")} == keys
    assert {c["episode_key"] for c in jsonl(run_dir / "chunks.jsonl")} == keys
    metrics = Counter(m["episode_key"] for m in jsonl(run_dir / "vllm_metrics.jsonl"))
    assert set(metrics) == keys and max(metrics.values()) == 1


def test_killed_twice_mid_episode_resumes_to_exactly_30_episodes(tmp_path):
    config_path = write_config(tmp_path, per_template=5, tool_ms=40)
    keys = expected_keys(config_path)
    assert len(keys) == 30
    results = tmp_path / "results"
    results.mkdir()
    run_dir = results / "r"

    killed = []
    for min_completed in (3, 12):
        proc = start(config_path, results, "r")
        key = wait_mid_episode(proc, run_dir, min_completed)
        kill(proc)
        killed.append(key)
        assert key not in completed(run_dir), "the kill did not land mid-episode"
    assert 12 <= len(completed(run_dir)) < 30

    proc = start(config_path, results, "r")
    assert proc.wait(timeout=120) == R.EXIT_OK
    assert_clean_run(run_dir, keys)
    assert set(killed) <= keys
    log = jsonl(run_dir / "runner_log.jsonl")
    assert [e["event"] for e in log].count("job_start") == 3
    assert [e["event"] for e in log].count("job_end") == 1  # the killed jobs never got there


def test_deadline_exits_3_and_the_next_job_completes(tmp_path):
    # The deadline clock starts before job setup (run dir, provenance, env.json), which can
    # take several seconds on a loaded Windows machine. 12 s leaves room for that plus at
    # least one episode, while 30 episodes at 150 ms per call (~20 s) cannot all fit.
    config_path = write_config(tmp_path, per_template=5, tool_ms=150)
    keys = expected_keys(config_path)
    results = tmp_path / "results"
    results.mkdir()
    run_dir = results / "d"

    proc = start(config_path, results, "d", "--deadline-s", "12.0")
    assert proc.wait(timeout=120) == R.EXIT_REQUEUE
    first = completed(run_dir)
    assert 0 < len(first) < len(keys)
    deadline_events = [e for e in jsonl(run_dir / "runner_log.jsonl") if e["event"] == "deadline"]
    assert len(deadline_events) == 1 and deadline_events[0]["from_history"] is True

    proc = start(config_path, results, "d")
    assert proc.wait(timeout=120) == R.EXIT_OK
    assert_clean_run(run_dir, keys)


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM delivery needs POSIX signals")
@pytest.mark.parametrize("grace_s, finishes", [(0.05, False), (30.0, True)])
def test_sigterm_exits_3_and_finishes_or_abandons_the_episode(tmp_path, grace_s, finishes):
    config_path = write_config(tmp_path, per_template=1, tool_ms=400, grace_s=grace_s)
    results = tmp_path / "results"
    results.mkdir()
    run_dir = results / "s"
    proc = start(config_path, results, "s")
    key = wait_mid_episode(proc, run_dir, 0)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=60) == R.EXIT_REQUEUE
    assert (key in completed(run_dir)) is finishes
    assert len(completed(run_dir)) == int(finishes)
    events = [e["event"] for e in jsonl(run_dir / "runner_log.jsonl")]
    assert "stop_requested" in events
    assert ("episode_abandoned" in events) is (not finishes)
    # The next job picks up where this one stopped.
    proc = start(config_path, results, "s")
    assert proc.wait(timeout=120) == R.EXIT_OK
    assert_clean_run(run_dir, expected_keys(config_path))
