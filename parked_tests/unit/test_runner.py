"""Benchmark runner (step 1.8), in process, against the oracle backend and fakes.

No GPU and no network: the oracle backend replays reference solutions, HTTP goes
through httpx.MockTransport. Run files are read as plain JSONL (not via analysis/).
"""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import openai
import pytest
import yaml
from openai.types.chat import ChatCompletionChunk

from bench import runner as R
from bench.fake_backend import ORACLE_MODEL, OracleClient, OracleSettings, call_groups
from specrt.llm.client import StreamFailure
from specrt.loop.serial import EpisodeFailure, EpisodeRun
from specrt.provenance import REPO_ROOT, tree_sha256
from specrt.replay import Cassette
from specrt.tools.domains.shopdesk import build_registry, generate_tasks
from specrt.tools.latency import ConstLatency, LogNormalLatency, latency_key

CONFIGS = REPO_ROOT / "bench" / "configs"
FIXTURES = REPO_ROOT / "tests" / "fixtures"
SRC_SHA = tree_sha256(REPO_ROOT / "src")
METRICS_KEYS = {"episode_key", "before", "after", "delta", "valid_for_episode", "error"}


def oracle_config(**changes):
    """A small, fast oracle config as a dict; `changes` replace top-level sections or
    are dotted 'section.key' updates."""
    data = {
        "run": {
            "name": "t",
            "repeats": 1,
            "warmup_episodes": 0,
            "record_cassettes": False,
            "initial_episode_estimate_s": 1.0,
            "connection_retry_backoff_s": 0.0,
            "max_consecutive_connection_failures": 2,
        },
        "backend": {"kind": "oracle"},
        "workload": {"data_seed": 0, "tasks": {"per_template": 1}},
        "arms": [{"name": "serial"}],
        "latency_profiles": [{"name": "zero", "scale": 0.0}],
    }
    for key, value in changes.items():
        if "." in key:
            section, field = key.split(".", 1)
            data[section][field] = value
        else:
            data[key] = value
    return data


def make(data, env=None):
    return R.parse_config(data, env=env or {})


def run(config, run_dir, **kwargs):
    kwargs.setdefault("install_signal_handlers", False)
    kwargs.setdefault("echo", lambda text: None)
    runner = R.BenchRunner(config, run_dir, run_id=kwargs.pop("run_id", "test"), **kwargs)
    return asyncio.run(runner.run())


def lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def summaries(run_dir):
    return lines(run_dir / "episodes.jsonl")


def log_events(run_dir, event=None):
    rows = lines(run_dir / "runner_log.jsonl")
    return [r for r in rows if event is None or r["event"] == event]


# --- Config ----------------------------------------------------------------------------


def test_smoke_config_expands_to_one_task_per_template():
    config = R.load_config(CONFIGS / "p1_baseline_smoke.yaml", env={})
    episodes = R.expand(config, SRC_SHA)
    assert config.backend.kind == "openai"
    assert [a.name for a in config.arms] == ["serial"]
    assert config.run.repeats == 1 and config.run.warmup_episodes == 1
    assert config.run.record_cassettes is True
    assert [(p.name, p.scale, dict(p.overrides)) for p in config.latency_profiles] == [
        ("default", 1.0, {})
    ]
    templates = [e.task.template for e in episodes]
    assert len(episodes) == 6 and len(set(templates)) == 6
    assert len({e.key for e in episodes}) == 6


def test_main_config_covers_all_tasks_three_repeats_and_three_profiles():
    config = R.load_config(CONFIGS / "p1_baseline_main.yaml", env={})
    episodes = R.expand(config, SRC_SHA)
    assert config.run.repeats >= 3 and config.run.record_cassettes is False
    assert len(config.latency_profiles) >= 3  # phases.md check 8
    assert len(R.select_tasks(config.workload)) == 60
    assert len(episodes) == 60 * config.run.repeats * len(config.latency_profiles)
    assert len({e.key for e in episodes}) == len(episodes)
    # Ordered arm -> profile -> repeat -> task: every task once before any repeat.
    assert [e.repeat for e in episodes[:60]] == [0] * 60


def test_environment_and_backend_overrides():
    data = yaml.safe_load((CONFIGS / "p1_baseline_smoke.yaml").read_text(encoding="utf-8"))
    env = {
        "SPECRT_VLLM_BASE_URL": "http://gpu:9000/v1",
        "SPECRT_MODEL": "m/x",
        "SPECRT_PARSER": "qwen3_xml",
        "SPECRT_DTYPE": "float16",
    }
    config = R.parse_config(data, env=env)
    assert (config.server.base_url, config.server.model) == ("http://gpu:9000/v1", "m/x")
    assert config.server.tool_call_parser == "qwen3_xml"
    assert config.server.root_url == "http://gpu:9000"
    assert config.cassette_meta.dtype == "float16"
    env["SPECRT_TOOL_CALL_PARSER"] = "hermes"  # wins over SPECRT_PARSER
    assert R.parse_config(data, env=env).server.tool_call_parser == "hermes"
    oracle = R.parse_config(data, env=env, backend_override="oracle")
    assert oracle.backend.kind == "oracle"
    assert (oracle.server.model, oracle.server.tool_call_parser) == (ORACLE_MODEL, "oracle")


def test_latency_profiles_parse_onto_profile_classes():
    config = make(
        oracle_config(
            latency_profiles=[
                {"name": "default"},
                {
                    "name": "mixed",
                    "scale": 2.0,
                    "overrides": {
                        "*": {"kind": "const", "ms": 5},
                        "get_shipment": {"kind": "lognormal", "p50_ms": 100, "p95_ms": 900},
                    },
                },
            ]
        )
    )
    default, mixed = config.latency_profiles
    names = [s.name for s in build_registry()]
    assert dict(default.plan("k", names).overrides) == {}
    plan = mixed.plan("k", names)
    assert plan.scale == 2.0
    assert plan.overrides["get_shipment"] == LogNormalLatency(100.0, 900.0)
    assert plan.overrides["get_customer"] == ConstLatency(5.0)
    assert set(plan.overrides) == set(names)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"run.bogus": 1}, "unknown keys"),
        ({"run.concurrency": 2}, "concurrency"),
        ({"backend": {"kind": "vllm"}}, "backend.kind"),
        ({"latency_profiles": [{"name": "x", "overrides": {"nope": {"kind": "const", "ms": 1}}}]},
         "unknown tools"),
        ({"latency_profiles": [{"name": "x", "overrides": {"*": {"kind": "gamma"}}}]}, "kind"),
        ({"latency_profiles": [{"name": "x", "overrides": {"*": {"kind": "const"}}}]},
         "missing keys"),
        ({"latency_profiles": [{"name": "x", "scale": -1}]}, "scale"),
        ({"arms": [{"name": "a"}, {"name": "a"}]}, "unique"),
        ({"workload": {"tasks": {"ids": ["shopdesk-nope-00"]}}}, "unknown task ids"),
    ],
)  # fmt: skip
def test_invalid_configs_are_rejected(change, message):
    with pytest.raises(R.ConfigError, match=message):
        config = make(oracle_config(**change))
        R.expand(config, SRC_SHA)


# --- Episode keys and latency fairness -------------------------------------------------


def two_arm_config():
    return make(oracle_config(arms=[{"name": "a"}, {"name": "b", "max_turns": 9}]))


def test_episode_key_depends_on_arm_repeat_profile_and_source():
    config = two_arm_config()
    arm_a, arm_b = config.arms
    profile = config.latency_profiles[0]
    ident_a = R.arm_identity(config, arm_a, profile)
    base = R.episode_key(ident_a, "t", 0, "src1")
    assert base == R.episode_key(ident_a, "t", 0, "src1")
    assert base != R.episode_key(ident_a, "t", 1, "src1")
    assert base != R.episode_key(ident_a, "t", 0, "src2")
    assert base != R.episode_key(ident_a, "u", 0, "src1")
    assert base != R.episode_key(R.arm_identity(config, arm_b, profile), "t", 0, "src1")
    other = R.LatencyProfileConfig("zero", 0.5)
    assert base != R.episode_key(R.arm_identity(config, arm_a, other), "t", 0, "src1")
    # The full expansion changes with the source hash.
    assert {e.key for e in R.expand(config, "s1")}.isdisjoint(e.key for e in R.expand(config, "s2"))


def test_injected_latency_is_identical_across_arms():
    """Phase 1 check 3, end to end through the runner's episode expansion."""
    config = make(
        oracle_config(
            arms=[{"name": "a"}, {"name": "b", "temperature": 0.7}],
            latency_profiles=[{"name": "default", "scale": 1.0}],
            run={"name": "t", "repeats": 2},
        )
    )
    registry = build_registry()
    names = [s.name for s in registry]
    episodes = R.expand(config, SRC_SHA)
    draws = {}
    for spec in episodes:
        key = latency_key(config.workload.name, spec.task.task_id, spec.repeat, 0)
        plan = spec.profile.plan(key, names)
        draws[(spec.arm.name, spec.task.task_id, spec.repeat)] = [
            plan.sample_s(s.name, ordinal, s.latency) for ordinal in range(8) for s in registry
        ]
    for (arm, task_id, repeat), values in draws.items():
        if arm == "a":
            assert draws[("b", task_id, repeat)] == values
            assert draws[("a", task_id, 1 - repeat)] != values
    keys = {(e.arm.name, e.task.task_id, e.repeat): e.key for e in episodes}
    assert all(keys[("a", t, r)] != keys[("b", t, r)] for (_, t, r) in keys)


def test_warmups_copy_pending_episodes_with_fresh_keys():
    config = make(oracle_config(**{"run.warmup_episodes": 8}))
    pending = R.expand(config, SRC_SHA)
    first = R.warmup_specs(config, pending, SRC_SHA, "job1")
    again = R.warmup_specs(config, pending, SRC_SHA, "job2")
    assert len(first) == 8 and all(w.warmup for w in first)
    assert [w.task.task_id for w in first[:6]] == [p.task.task_id for p in pending]
    assert len({w.key for w in first} | {w.key for w in again} | {p.key for p in pending}) == 22
    assert R.warmup_specs(config, [], SRC_SHA, "job1") == []


def test_p95_is_nearest_rank():
    assert R.p95([1.0]) == 1.0
    assert R.p95(list(map(float, range(1, 21)))) == 19.0
    assert R.p95([5.0, 1.0, 3.0]) == 5.0


# --- Oracle backend ----------------------------------------------------------------------


def test_oracle_groups_consecutive_calls_to_the_same_tool():
    task = next(t for t in generate_tasks(0) if t.template == "open_orders")
    groups = call_groups(task.reference_calls)
    assert groups[:2] == [[0], [1]] and len(groups[2]) == len(task.reference_calls) - 2 >= 2
    assert all(len(g) == 1 for g in call_groups(task.reference_calls, group=False))


def test_oracle_rejects_unknown_prompts():
    client = OracleClient(generate_tasks(0), OracleSettings())
    with pytest.raises(ValueError, match="no task"):
        asyncio.run(client.chat.completions.create(model="m", messages=[
            {"role": "system", "content": "s"}, {"role": "user", "content": "??"}]))  # fmt: skip


# --- Full runs -------------------------------------------------------------------------


def test_oracle_smoke_run_writes_the_adr_run_directory(tmp_path):
    config = make(
        oracle_config(
            **{"run.warmup_episodes": 1, "run.record_cassettes": True},
            latency_profiles=[{"name": "tiny", "scale": 0.01}],
        )
    )
    run_dir = tmp_path / "run"
    assert run(config, run_dir) == R.EXIT_OK

    for name in ("config.yaml", "env.json", "episodes.jsonl", "spans.jsonl", "chunks.jsonl",
                 "vllm_metrics.jsonl", "cassettes", "runner_log.jsonl"):  # fmt: skip
        assert (run_dir / name).exists(), name

    rows = summaries(run_dir)
    assert len(rows) == 7
    assert all(tuple(row) == R.SUMMARY_FIELDS for row in rows)
    warm = [r for r in rows if r["warmup"]]
    real = [r for r in rows if not r["warmup"]]
    assert len(warm) == 1 and rows[0]["warmup"] is True
    assert {r["episode_key"] for r in real} == {e.key for e in R.expand(config, SRC_SHA)}
    assert all(r["success"] and r["reasons"] == [] and r["error"] is None for r in rows)
    assert all(r["stop_reason"] == "final" and r["model"] == ORACLE_MODEL for r in rows)
    assert all(r["git_sha"] and r["run_id"] == "test" and r["seed"] == 0 for r in rows)
    assert all(r["n_turns"] == len(r["turns"]) for r in rows)
    assert all(r["n_tool_calls"] == sum(len(t["tools"]) for t in r["turns"]) for r in rows)
    assert all(r["latency_profile"] == "tiny" and r["latency_scale"] == 0.01 for r in rows)
    assert any(len(t["tools"]) >= 2 for r in rows for t in r["turns"])  # multi-call turns

    keys = {r["episode_key"] for r in rows}
    metrics = lines(run_dir / "vllm_metrics.jsonl")
    assert [m["episode_key"] for m in metrics] == [r["episode_key"] for r in rows]
    assert all(set(m) == METRICS_KEYS and m["valid_for_episode"] is False for m in metrics)
    assert all(m["error"] == "metrics scraping disabled" for m in metrics)
    chunk_keys = {c["episode_key"] for c in lines(run_dir / "chunks.jsonl")}
    assert chunk_keys == keys
    roots = [s for s in lines(run_dir / "spans.jsonl") if s["name"] == "agent.episode"]
    assert sorted(s["episode_key"] for s in roots) == sorted(keys)
    assert sum(s["attributes"]["specrt.warmup"] for s in roots) == 1

    cassettes = sorted((run_dir / "cassettes").glob("*.json"))
    assert {p.stem for p in cassettes} == {r["episode_key"] for r in real}
    by_key = {r["episode_key"]: r for r in rows}
    for path in cassettes:
        cassette = Cassette.load(path)
        assert cassette.meta.synthetic is True and cassette.meta.model == ORACLE_MODEL
        assert cassette.meta.task_id == by_key[path.stem]["task_id"]
        assert cassette.expected.final_text == by_key[path.stem]["final_text"]
        assert cassette.expected.span_shape[0] == "0:agent.episode"
        assert len(cassette.llm) == by_key[path.stem]["n_turns"]

    stored = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert stored == config.to_dict()
    env = json.loads((run_dir / "env.json").read_text(encoding="utf-8"))
    assert env["source"]["src_sha256"] == SRC_SHA
    assert env["packages"]["openai"] == openai.__version__
    assert env["server"]["skipped"] == "oracle backend"
    assert {"python", "platform", "nvidia_smi", "nvidia_smi_error", "cassette_meta"} <= set(env)
    assert len(log_events(run_dir, "episode_start")) == 7


def test_resume_skips_completed_episodes_and_reruns_warmups(tmp_path):
    config = make(oracle_config(**{"run.warmup_episodes": 1}))
    run_dir = tmp_path / "run"
    assert run(config, run_dir, max_episodes=2) == R.EXIT_OK
    first = summaries(run_dir)
    assert [r["warmup"] for r in first] == [True, False, False]

    assert run(config, run_dir) == R.EXIT_OK
    rows = summaries(run_dir)
    real = [r["episode_key"] for r in rows if not r["warmup"]]
    assert len(real) == len(set(real)) == 6
    assert real[:2] == [r["episode_key"] for r in first if not r["warmup"]]
    assert len({r["episode_key"] for r in rows if r["warmup"]}) == 2  # one per job

    before = (run_dir / "episodes.jsonl").read_bytes()
    assert run(config, run_dir) == R.EXIT_OK  # nothing pending: no warmup either
    assert (run_dir / "episodes.jsonl").read_bytes() == before
    assert len(log_events(run_dir, "job_start")) == 3


def test_torn_lines_and_incomplete_episode_lines_are_repaired_on_resume(tmp_path):
    config = make(oracle_config())
    run_dir = tmp_path / "run"
    assert run(config, run_dir, max_episodes=2) == R.EXIT_OK
    done = {r["episode_key"] for r in summaries(run_dir)}
    pending = next(e.key for e in R.expand(config, SRC_SHA) if e.key not in done)
    # A killed job: orphan spans/chunks of a pending episode, then torn last lines.
    orphan = {"name": "agent.episode", "episode_key": pending, "span_id": "x"}
    with (run_dir / "spans.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(orphan) + "\n" + '{"name": "chat m", "episode_k')
    with (run_dir / "chunks.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"episode_key": pending, "turn_index": 0, "chunk_index": 0}) + "\n")
    with (run_dir / "episodes.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write('{"episode_key": "' + pending + '", "run_id": "te')

    assert run(config, run_dir) == R.EXIT_OK
    rows = summaries(run_dir)  # parses every line: nothing torn is left
    keys = [r["episode_key"] for r in rows]
    assert len(keys) == len(set(keys)) == 6
    roots = [s for s in lines(run_dir / "spans.jsonl") if s["name"] == "agent.episode"]
    assert sorted(s["episode_key"] for s in roots) == sorted(keys)
    assert all("span_id" in s and s["span_id"] != "x" for s in roots)
    chunk_lines = lines(run_dir / "chunks.jsonl")
    assert all("raw" in c for c in chunk_lines)
    (repaired,) = log_events(run_dir, "repaired_torn_lines")
    assert set(repaired["bytes_dropped"]) == {"episodes.jsonl", "spans.jsonl"}
    (dropped,) = log_events(run_dir, "dropped_incomplete_episode_lines")
    assert dropped["lines"] == {"spans.jsonl": 1, "chunks.jsonl": 1}


def test_repair_torn_tail_handles_long_and_newline_free_files(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_bytes(b"a" * 200_000)
    assert R.repair_torn_tail(path) == 200_000 and path.read_bytes() == b""
    path.write_bytes(b"{}\n" + b"b" * 100_000)
    assert R.repair_torn_tail(path) == 100_000 and path.read_bytes() == b"{}\n"
    assert R.repair_torn_tail(path) == 0
    assert R.repair_torn_tail(tmp_path / "missing.jsonl") == 0


def test_changed_config_or_source_refuses_to_resume(tmp_path):
    config = make(oracle_config())
    run_dir = tmp_path / "run"
    assert run(config, run_dir, max_episodes=1) == R.EXIT_OK
    more_repeats = make(oracle_config(run={**oracle_config()["run"], "repeats": 2}))
    assert run(more_repeats, run_dir) == R.EXIT_CONFIG
    # Operational settings may change between jobs.
    relaxed = make(oracle_config(**{"run.sigterm_grace_s": 99.0, "run.warmup_episodes": 1}))
    assert run(relaxed, run_dir, max_episodes=1) == R.EXIT_OK
    env = json.loads((run_dir / "env.json").read_text(encoding="utf-8"))
    env["source"]["src_sha256"] = "0" * 64
    (run_dir / "env.json").write_text(json.dumps(env), encoding="utf-8")
    assert run(config, run_dir) == R.EXIT_CONFIG
    assert len(log_events(run_dir, "config_error")) == 2


# --- Deadline and stop -----------------------------------------------------------------


def test_deadline_exits_3_before_an_episode_that_cannot_fit(tmp_path):
    config = make(oracle_config(**{"run.initial_episode_estimate_s": 100.0}))
    run_dir = tmp_path / "run"
    assert run(config, run_dir, deadline_s=149.0) == R.EXIT_REQUEUE
    assert summaries(run_dir) == []
    (event,) = log_events(run_dir, "deadline")
    assert event["needed_s"] == 150.0 and event["from_history"] is False
    # With history, the p95 of completed episodes replaces the initial estimate.
    assert run(config, run_dir, max_episodes=2) == R.EXIT_OK
    assert run(config, run_dir, deadline_s=0.0) == R.EXIT_REQUEUE
    assert log_events(run_dir, "deadline")[-1]["from_history"] is True
    assert run(config, run_dir, deadline_s=3600.0) == R.EXIT_OK
    assert len(summaries(run_dir)) == 6


async def _run_and_stop(config, run_dir, delay_s):
    """Request a stop `delay_s` after the first episode starts (what SIGTERM does)."""
    runner = R.BenchRunner(
        config, run_dir, run_id="t", install_signal_handlers=False, echo=lambda t: None
    )
    loop, log = asyncio.get_running_loop(), runner.log

    def log_and_stop(event, **fields):
        log(event, **fields)
        if event == "episode_start":
            loop.call_later(delay_s, runner.request_stop, "test")

    runner.log = log_and_stop
    return await runner.run()


def slow_config(grace_s):
    return make(
        oracle_config(
            **{"run.sigterm_grace_s": grace_s},
            latency_profiles=[{"name": "slow", "overrides": {"*": {"kind": "const", "ms": 150}}}],
        )
    )


def test_stop_abandons_the_episode_when_the_grace_period_expires(tmp_path):
    run_dir = tmp_path / "run"
    code = asyncio.run(_run_and_stop(slow_config(0.0), run_dir, 0.05))
    assert code == R.EXIT_REQUEUE
    assert summaries(run_dir) == []
    (abandoned,) = log_events(run_dir, "episode_abandoned")
    assert "grace period" in abandoned["reason"]
    # An abandoned episode emits nothing; the next job runs it again.
    assert lines(run_dir / "spans.jsonl") == []
    assert lines(run_dir / "chunks.jsonl") == []


def test_stop_lets_the_current_episode_finish_within_the_grace_period(tmp_path):
    run_dir = tmp_path / "run"
    code = asyncio.run(_run_and_stop(slow_config(30.0), run_dir, 0.05))
    assert code == R.EXIT_REQUEUE
    (row,) = summaries(run_dir)
    assert row["success"] is True
    assert log_events(run_dir, "episode_abandoned") == []
    assert len(log_events(run_dir, "episode_start")) == 1


# --- Failure policy ----------------------------------------------------------------------


def chunk(delta=None, finish=None):
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return ChatCompletionChunk.model_validate(
        {"id": "x", "model": "m", "created": 1, "object": "chat.completion.chunk",
         "choices": choices}
    )  # fmt: skip


class Stream:
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return None

    async def __aiter__(self):
        for item in self.chunks:
            yield item


class ScriptedClient:
    """Fails the first `failures` requests with `error`, then (optionally) delegates."""

    def __init__(self, error, failures=10**9, delegate=None):
        self.error, self.failures, self.delegate = error, failures, delegate
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            if isinstance(self.error, BaseException):
                raise self.error
            return self.error()
        return await self.delegate.chat.completions.create(**kwargs)

    async def close(self):
        return None


def connection_error():
    return openai.APIConnectionError(request=httpx.Request("POST", "http://x/v1/chat"))


def test_malformed_stream_writes_a_failed_summary(tmp_path):
    no_finish = ScriptedClient(lambda: Stream([chunk({"content": "half an answ"})]))
    config = make(oracle_config(workload={"tasks": {"per_template": 1}}))
    run_dir = tmp_path / "run"
    assert run(config, run_dir, client=no_finish, max_episodes=2) == R.EXIT_OK
    rows = summaries(run_dir)
    assert len(rows) == 2
    for row in rows:
        assert row["success"] is False and row["reasons"] is None
        assert "finish reason" in row["error"] and row["stop_reason"] is None
        assert row["n_turns"] == 0 and row["turns"] == []
    roots = [s for s in lines(run_dir / "spans.jsonl") if s["name"] == "agent.episode"]
    assert [s["status"] for s in roots] == ["ERROR", "ERROR"]
    assert all(s["attributes"]["specrt.success"] is False for s in roots)
    # The partial chunk of the failed turn is still logged.
    assert len(lines(run_dir / "chunks.jsonl")) == 2


def test_rejected_request_writes_a_failed_summary(tmp_path):
    response = httpx.Response(400, request=httpx.Request("POST", "http://x/v1/chat"))
    bad = ScriptedClient(openai.BadRequestError("context too long", response=response, body=None))
    run_dir = tmp_path / "run"
    assert run(make(oracle_config()), run_dir, client=bad, max_episodes=1) == R.EXIT_OK
    (row,) = summaries(run_dir)
    assert row["success"] is False and "context too long" in row["error"]


def test_connection_failures_abort_with_exit_4_and_no_summary(tmp_path):
    client = ScriptedClient(connection_error())
    run_dir = tmp_path / "run"
    assert run(make(oracle_config()), run_dir, client=client) == R.EXIT_SERVER_UNREACHABLE
    assert client.calls == 2  # max_consecutive_connection_failures, same episode retried
    assert summaries(run_dir) == [] and lines(run_dir / "spans.jsonl") == []
    assert lines(run_dir / "vllm_metrics.jsonl") == []
    failures = log_events(run_dir, "connection_failure")
    assert len(failures) == 2 and failures[0]["episode_key"] == failures[1]["episode_key"]
    assert len(log_events(run_dir, "server_unreachable")) == 1


def test_a_transient_connection_failure_retries_the_same_episode(tmp_path):
    oracle = OracleClient(generate_tasks(0))
    client = ScriptedClient(connection_error(), failures=1, delegate=oracle)
    run_dir = tmp_path / "run"
    assert run(make(oracle_config()), run_dir, client=client) == R.EXIT_OK
    rows = summaries(run_dir)
    assert len(rows) == 6 and all(r["success"] for r in rows)
    (failure,) = log_events(run_dir, "connection_failure")
    assert failure["episode_key"] == rows[0]["episode_key"]


def _failure(cause):
    try:
        try:
            raise cause
        except Exception as exc:
            raise EpisodeFailure("turn 0: failed", EpisodeRun()) from exc
    except EpisodeFailure as failure:
        return failure


def test_connection_failure_classification():
    request = httpx.Request("POST", "http://x")

    def status(code):
        return openai.APIStatusError("s", response=httpx.Response(code, request=request), body=None)

    def wrapped(exc):
        try:
            raise exc
        except Exception as inner:
            failure = StreamFailure("Failed while reading stream", [])
            failure.__cause__ = inner
            return failure

    assert R.is_connection_failure(_failure(connection_error()))
    assert R.is_connection_failure(_failure(openai.APITimeoutError(request=request)))
    assert R.is_connection_failure(_failure(status(503)))
    assert R.is_connection_failure(_failure(wrapped(httpx.RemoteProtocolError("peer closed"))))
    assert R.is_connection_failure(_failure(ConnectionResetError()))
    assert not R.is_connection_failure(_failure(status(400)))
    assert not R.is_connection_failure(_failure(status(500)))
    assert not R.is_connection_failure(_failure(StreamFailure("no finish reason", [])))
    assert not R.is_connection_failure(_failure(ValueError("bad json")))


# --- vLLM metrics and prefix cache -------------------------------------------------------


def test_metrics_lines_from_a_mock_server(tmp_path):
    texts = [
        (FIXTURES / f"vllm_0.10.2_metrics_{stage}.txt").read_text(encoding="utf-8")
        for stage in ("before", "after")
    ]
    scrapes = []

    def handler(request):
        scrapes.append(str(request.url))
        return httpx.Response(200, text=texts[(len(scrapes) - 1) % 2])

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    config = make(oracle_config(**{"run.warmup_episodes": 1}))
    config = replace(config, server=replace(config.server, metrics_url="http://vllm.test/metrics"))
    run_dir = tmp_path / "run"
    assert run(config, run_dir, http_client=http, max_episodes=2) == R.EXIT_OK
    assert scrapes == ["http://vllm.test/metrics"] * 6
    metrics = lines(run_dir / "vllm_metrics.jsonl")
    assert [m["episode_key"] for m in metrics] == [r["episode_key"] for r in summaries(run_dir)]
    for line in metrics:
        assert set(line) == METRICS_KEYS
        assert line["valid_for_episode"] is True and line["error"] is None
        delta = line["delta"]
        assert delta["vllm:prompt_tokens_total"] > 0
        assert delta["vllm:prefix_cache_hits_total"] <= delta["vllm:prefix_cache_queries_total"]


def test_unreachable_metrics_endpoint_is_recorded_not_raised(tmp_path):
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    http = httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    config = make(oracle_config())
    config = replace(config, server=replace(config.server, metrics_url="http://vllm.test/metrics"))
    run_dir = tmp_path / "run"
    assert run(config, run_dir, http_client=http, max_episodes=1) == R.EXIT_OK
    (line,) = lines(run_dir / "vllm_metrics.jsonl")
    assert line["valid_for_episode"] is False and line["delta"] is None
    assert "before: scrape" in line["error"] and "ConnectError" in line["error"]
    assert summaries(run_dir)[0]["success"] is True


@pytest.mark.parametrize("status, ok", [(200, True), (404, False)])
def test_reset_prefix_cache_reports_the_server_answer(status, ok):
    seen = []

    def handler(request):
        seen.append((request.method, str(request.url)))
        return httpx.Response(status, text="" if ok else '{"detail":"Not Found"}')

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return await R.reset_prefix_cache(http, "http://vllm.test")

    result = asyncio.run(go())
    assert seen == [("POST", "http://vllm.test/reset_prefix_cache")]
    assert result["ok"] is ok and result["status"] == status


def test_prefix_cache_reset_runs_between_arms_only(tmp_path):
    run_dir = tmp_path / "run"
    assert run(two_arm_config(), run_dir) == R.EXIT_OK
    (event,) = log_events(run_dir, "prefix_cache_reset")
    assert (event["previous_arm"], event["next_arm"]) == ("a", "b")
    assert event["skipped"] == "oracle backend"
    assert len(summaries(run_dir)) == 12


# --- CLI and export --------------------------------------------------------------------


def test_cli_runs_a_config_and_exports_a_cassette(tmp_path, capsys):
    data = oracle_config(**{"run.record_cassettes": True})
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    args = ["--config", str(path), "--results-dir", str(tmp_path), "--run-id", "cli"]
    assert R.main([*args, "--max-episodes", "1"]) == R.EXIT_OK
    (row,) = summaries(tmp_path / "cli")
    assert R.main(["--config", str(tmp_path / "missing.yaml")]) == R.EXIT_CONFIG

    dest = tmp_path / "exported"
    key = row["episode_key"]
    assert R.main(["--export-cassette", str(tmp_path / "cli"), key, str(dest)]) == R.EXIT_OK
    assert Cassette.load(dest / f"{key}.json").episode_key == key
    assert json.loads((dest / f"{key}.episode.json").read_text(encoding="utf-8")) == row
    assert "1 to run in this job" in capsys.readouterr().out


def test_default_run_id_names_the_config():
    assert R.default_run_id(make(oracle_config())).startswith("t-")
