"""Resumable benchmark runner (one episode = arm x latency profile x task x repeat).

phases.md step 1.8; run directory, clock and line formats are ADR 0006; latency seeding
is ADR 0005.

Usage:
  python -m bench.runner --config bench/configs/p1_baseline_smoke.yaml
      [--deadline-s N] [--max-episodes N] [--run-id ID] [--results-dir DIR]
      [--backend openai|oracle]
  python -m bench.runner --export-cassette RUN_DIR EPISODE_KEY DEST_DIR

Exit codes:
  0  every episode of the config is complete (or --max-episodes were run)
  1  unexpected error (traceback), for example a tool bug (ADR 0005: voids the episode)
  2  config or run-directory error, including a resume whose config or src/ differs
  3  requeue: the deadline cannot fit another episode, or SIGTERM/SIGINT stopped the run
  4  the server was unreachable for `max_consecutive_connection_failures` attempts in a row

Run directory `<results-dir>/<run-id>/` (ADR 0006):
  config.yaml         resolved config, written by the first job; later jobs must match it
  env.json            versions, platform, nvidia-smi, source provenance, server models
  episodes.jsonl      one summary line per finished episode, written LAST and fsynced
  spans.jsonl         JsonlSpanExporter output
  chunks.jsonl        ChunkLog output, keyed by episode_key
  vllm_metrics.jsonl  one line per finished episode
  cassettes/          <episode_key>.json, only with `record_cassettes: true`
  runner_log.jsonl    (addition to ADR 0006) job starts, episode starts, prefix-cache
                      resets, deadline/signal/connection events, resume repairs

Episode keys. `episode_key = sha256(canonical_json([arm_identity, task_id, repeat,
src_sha256]))`. `arm_identity` holds the arm name and its LoopConfig (which includes the
model), the parser, the backend, the workload and its data seed, the concurrency level and
the latency profile (name, scale, exact per-tool overrides). `src_sha256` is the content
hash of `src/` (specrt.provenance.tree_sha256), so a code change gives new keys. A JSON
list is hashed instead of the string concatenation in phases.md, because concatenation
is ambiguous ("a1"+"2" == "a"+"12"). Warmup episodes add a per-job nonce, so each job's
warmups are new episodes, tagged `warmup: true` and dropped by analysis.

Injected latency never depends on the arm: every episode uses
`LatencyPlan(latency_key(workload, task_id, repeat, data_seed), scale, overrides)`.

Resume. A job reads the completed keys from episodes.jsonl and skips them. Before that it
(1) truncates a torn last line in every JSONL file (a SIGKILL mid-write), and (2) drops
lines of incomplete episodes from spans/chunks/vllm_metrics. Step (2) matters because a
retried episode has the same key: without it, a job killed between span emission and the
summary line would leave a second copy of that episode's spans for analysis to pick up.
Within one job, an episode that is abandoned (connection failure, stop) emits no spans.

Deadline. Before every episode (warmups included) the runner requires
`remaining > p95(episode wall time) * deadline_factor` (1.5), with the p95 taken from this
run's completed episodes (`e2e_s` from earlier jobs, full wall time from this job), or
`initial_episode_estimate_s` when there are none. Otherwise it exits 3.

Signals. The first SIGTERM/SIGINT sets a stop flag: no new episode starts, and the current
one gets `sigterm_grace_s` to finish (then it is written normally). If it does not finish
in time, or a second signal arrives, it is cancelled and abandoned (no summary line).
Either way the exit code is 3.

Failure policy.
- The episode raised `EpisodeFailure` (malformed stream, rejected request, max context):
  it is written with `success: false` and `error` set; `reasons` is null.
- A connection-type failure (server unreachable, timeout, connection reset, HTTP
  502/503/504): no summary line; the episode is retried after a backoff, and after
  `max_consecutive_connection_failures` in a row the runner exits 4.
- Any other exception propagates (exit 1).

Prefix cache. Between two arms the runner POSTs `<server root>/reset_prefix_cache` and
logs the HTTP status and body in runner_log.jsonl. vLLM may only expose this route with
`VLLM_SERVER_DEV_MODE=1` (unverified on 0.10.2). A non-2xx answer is logged as "not
reset"; the runner never restarts vLLM itself. Phase 1 has one arm, so it never fires.

The oracle backend (bench/fake_backend.py) is for tests and offline development only.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import enum
import hashlib
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter_ns, time_ns
from typing import Any, TypeVar

if __package__ in (None, ""):  # run as `python bench/runner.py`
    _ROOT = Path(__file__).resolve().parents[1]
    for _path in (_ROOT / "src", _ROOT):
        if str(_path) not in sys.path:
            sys.path.insert(0, str(_path))

import httpx  # noqa: E402
import openai  # noqa: E402
import yaml  # noqa: E402
from opentelemetry.sdk.trace import ReadableSpan  # noqa: E402
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult  # noqa: E402

from bench.fake_backend import ORACLE_MODEL, OracleClient, OracleSettings  # noqa: E402
from specrt.llm.chunklog import ChunkLog  # noqa: E402
from specrt.loop.serial import (  # noqa: E402
    EpisodeFailure,
    EpisodeRun,
    LoopConfig,
    run_serial_episode,
)
from specrt.provenance import REPO_ROOT, provenance_label, source_provenance  # noqa: E402
from specrt.replay import (  # noqa: E402
    CassetteMeta,
    CassetteRecorder,
    RecordingClient,
    RecordingExecutor,
    span_shape,
)
from specrt.telemetry import (  # noqa: E402
    EpisodeIndex,
    EpisodeInfo,
    EpisodeMetrics,
    EpisodeTrace,
    ScrapeResult,
    Telemetry,
    VllmMetricsScraper,
    episode_metrics,
)
from specrt.telemetry.jsonl_exporter import span_to_line  # noqa: E402
from specrt.tools.domains.shopdesk import (  # noqa: E402
    SYSTEM_PROMPT,
    WORKLOAD,
    Task,
    build_registry,
    check_success,
    generate_shop,
    generate_tasks,
)
from specrt.tools.latency import (  # noqa: E402
    ConstLatency,
    EmpiricalLatency,
    LatencyPlan,
    LatencyProfile,
    LogNormalLatency,
    latency_key,
)
from specrt.tools.registry import ToolExecutor, ToolRegistry  # noqa: E402

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2
EXIT_REQUEUE = 3
EXIT_SERVER_UNREACHABLE = 4

DEFAULT_RESULTS_DIR = REPO_ROOT / "bench" / "results"
ORACLE_PARSER = "oracle"

# ADR 0006 episodes.jsonl fields, in order.
SUMMARY_FIELDS: tuple[str, ...] = (
    "episode_key",
    "run_id",
    "arm",
    "workload",
    "task_id",
    "repeat",
    "seed",
    "git_sha",
    "model",
    "tool_call_parser",
    "latency_profile",
    "latency_scale",
    "concurrency_level",
    "warmup",
    "success",
    "reasons",
    "error",
    "stop_reason",
    "n_turns",
    "n_tool_calls",
    "e2e_s",
    "wall_origin_ns",
    "turns",
    "final_text",
)

JSONL_FILES = ("episodes.jsonl", "spans.jsonl", "chunks.jsonl", "vllm_metrics.jsonl")


class ConfigError(ValueError):
    """The config file is invalid, or does not match the run directory."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# --- Config ------------------------------------------------------------------------------


_PROFILE_KEYS: dict[str, tuple[set[str], set[str]]] = {
    # kind: (required keys, optional keys)
    "const": ({"ms"}, set()),
    "lognormal": ({"p50_ms", "p95_ms"}, {"cap_ms"}),
    "empirical": ({"samples_ms"}, set()),
}


def _profile_from_dict(spec: Mapping[str, Any], where: str) -> LatencyProfile:
    """`{kind: const, ms}`, `{kind: lognormal, p50_ms, p95_ms[, cap_ms]}` or
    `{kind: empirical, samples_ms: [...]}`, mapped onto specrt.tools.latency classes."""
    if not isinstance(spec, Mapping):
        raise ConfigError(f"{where}: expected a mapping")
    data = dict(spec)
    kind = data.pop("kind", None)
    if kind not in _PROFILE_KEYS:
        raise ConfigError(f"{where}: kind must be const, lognormal or empirical, got {kind!r}")
    required, optional = _PROFILE_KEYS[kind]
    missing, unknown = required - set(data), set(data) - required - optional
    if missing or unknown:
        raise ConfigError(
            f"{where}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}"
        )
    try:
        if kind == "const":
            return ConstLatency(float(data["ms"]))
        if kind == "lognormal":
            cap = data.get("cap_ms")
            return LogNormalLatency(
                float(data["p50_ms"]), float(data["p95_ms"]), None if cap is None else float(cap)
            )
        return EmpiricalLatency(tuple(float(v) for v in data["samples_ms"]))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}: {exc}") from exc


def _profile_to_dict(profile: LatencyProfile) -> dict[str, Any]:
    if isinstance(profile, ConstLatency):
        return {"kind": "const", "ms": profile.ms}
    if isinstance(profile, LogNormalLatency):
        return {
            "kind": "lognormal",
            "p50_ms": profile.p50_ms,
            "p95_ms": profile.p95_ms,
            "cap_ms": profile.cap_ms,
        }
    return {"kind": "empirical", "samples_ms": list(profile.samples_ms)}


@dataclass(frozen=True)
class RunSettings:
    name: str = "run"
    repeats: int = 1
    warmup_episodes: int = 0
    concurrency: int = 1
    record_cassettes: bool = False
    initial_episode_estimate_s: float = 120.0
    deadline_factor: float = 1.5
    sigterm_grace_s: float = 20.0
    max_consecutive_connection_failures: int = 3
    connection_retry_backoff_s: float = 5.0
    otlp_endpoint: str | None = None


@dataclass(frozen=True)
class ServerConfig:
    base_url: str = "http://localhost:8000/v1"
    model: str = "Qwen/Qwen3-4B-Instruct-2507"
    tool_call_parser: str = "hermes"
    # Default for the openai backend: <server root>/metrics. Set it to scrape with the
    # oracle backend too (tests); scraping is off for the oracle otherwise.
    metrics_url: str | None = None
    api_key: str = "EMPTY"
    request_timeout_s: float = 600.0
    reset_prefix_cache: bool = True

    @property
    def root_url(self) -> str:
        root = self.base_url.rstrip("/")
        return root[: -len("/v1")] if root.endswith("/v1") else root


@dataclass(frozen=True)
class BackendConfig:
    kind: str = "openai"  # openai | oracle
    oracle: OracleSettings = field(default_factory=OracleSettings)

    def identity(self) -> dict[str, Any]:
        if self.kind == "oracle":
            return {"kind": "oracle", **asdict(self.oracle)}
        return {"kind": self.kind}


@dataclass(frozen=True)
class TaskSelection:
    mode: str = "all"  # all | per_template | ids
    per_template: int = 0
    ids: tuple[str, ...] = ()

    def to_dict(self) -> Any:
        if self.mode == "all":
            return "all"
        if self.mode == "per_template":
            return {"per_template": self.per_template}
        return {"ids": list(self.ids)}


@dataclass(frozen=True)
class WorkloadConfig:
    name: str = WORKLOAD
    data_seed: int = 0
    tasks: TaskSelection = field(default_factory=TaskSelection)


@dataclass(frozen=True)
class ArmConfig:
    name: str
    temperature: float = 0.0
    seed: int = 42
    max_turns: int = 15
    realistic_volatile_header: bool = False

    def loop_config(self, model: str) -> LoopConfig:
        return LoopConfig(
            model=model,
            temperature=self.temperature,
            seed=self.seed,
            max_turns=self.max_turns,
            realistic_volatile_header=self.realistic_volatile_header,
        )


@dataclass(frozen=True)
class LatencyProfileConfig:
    """A named latency setting. `overrides` maps a tool name, or "*" for every tool
    without its own override, to a profile. No overrides = each tool's built-in profile."""

    name: str
    scale: float = 1.0
    overrides: Mapping[str, LatencyProfile] = field(default_factory=dict)

    def plan(self, key: str, tool_names: Iterable[str]) -> LatencyPlan:
        wildcard = self.overrides.get("*")
        resolved: dict[str, LatencyProfile] = {}
        for tool in tool_names:
            profile = self.overrides.get(tool, wildcard)
            if profile is not None:
                resolved[tool] = profile
        return LatencyPlan(key, self.scale, resolved)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "scale": self.scale,
            "overrides": {tool: _profile_to_dict(p) for tool, p in sorted(self.overrides.items())},
        }


@dataclass(frozen=True)
class CassetteMetaConfig:
    revision: str | None = None
    dtype: str | None = None
    gpu: str | None = None
    vllm_version: str | None = None


@dataclass(frozen=True)
class BenchConfig:
    run: RunSettings
    server: ServerConfig
    backend: BackendConfig
    workload: WorkloadConfig
    arms: tuple[ArmConfig, ...]
    latency_profiles: tuple[LatencyProfileConfig, ...]
    cassette_meta: CassetteMetaConfig = field(default_factory=CassetteMetaConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run": asdict(self.run),
            "server": asdict(self.server),
            "backend": {"kind": self.backend.kind, "oracle": asdict(self.backend.oracle)},
            "workload": {
                "name": self.workload.name,
                "data_seed": self.workload.data_seed,
                "tasks": self.workload.tasks.to_dict(),
            },
            "arms": [asdict(arm) for arm in self.arms],
            "latency_profiles": [p.to_dict() for p in self.latency_profiles],
            "cassette_meta": asdict(self.cassette_meta),
        }


# Settings that may change between the jobs of one run (they do not change what an
# episode is). Everything else must match the run directory's config.yaml on resume.
OPERATIONAL_KEYS: dict[str, tuple[str, ...]] = {
    "run": (
        "name",
        "warmup_episodes",
        "record_cassettes",
        "initial_episode_estimate_s",
        "deadline_factor",
        "sigterm_grace_s",
        "max_consecutive_connection_failures",
        "connection_retry_backoff_s",
        "otlp_endpoint",
    ),
    "server": ("base_url", "metrics_url", "api_key", "request_timeout_s", "reset_prefix_cache"),
    "cassette_meta": ("revision", "dtype", "gpu", "vllm_version"),
}


def identity_view(config_dict: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a resolved config that defines the run's episodes."""
    view = json.loads(json.dumps(config_dict))
    for section, keys in OPERATIONAL_KEYS.items():
        for key in keys:
            view.get(section, {}).pop(key, None)
    return dict(view)


def _section(data: Mapping[str, Any], name: str, allowed: Iterable[str]) -> dict[str, Any]:
    value = data.get(name) or {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"{name}: expected a mapping, got {type(value).__name__}")
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise ConfigError(f"{name}: unknown keys {unknown}")
    return dict(value)


def _fields(cls: type) -> tuple[str, ...]:
    return tuple(cls.__dataclass_fields__)


def parse_config(
    data: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None = None,
    backend_override: str | None = None,
) -> BenchConfig:
    """Build a BenchConfig from parsed YAML. Precedence: CLI > environment > file.

    Environment overrides (server only): SPECRT_VLLM_BASE_URL, SPECRT_MODEL,
    SPECRT_TOOL_CALL_PARSER (or SPECRT_PARSER, as used by the deploy scripts),
    SPECRT_VLLM_METRICS_URL. Cassette meta: SPECRT_MODEL_REVISION, SPECRT_DTYPE,
    SPECRT_GPU_NAME, SPECRT_VLLM_VERSION. The oracle backend replaces the model with
    `specrt-oracle` and the parser with `oracle`.
    """
    env = os.environ if env is None else env
    top = {"run", "server", "backend", "workload", "arms", "latency_profiles", "cassette_meta"}
    unknown = sorted(set(data) - top)
    if unknown:
        raise ConfigError(f"unknown top-level keys {unknown}")

    run = RunSettings(**_section(data, "run", _fields(RunSettings)))
    if run.concurrency != 1:
        raise ConfigError("run.concurrency must be 1 in Phase 1 (the serial loop)")
    if run.repeats < 1 or run.warmup_episodes < 0:
        raise ConfigError("run.repeats must be >= 1 and run.warmup_episodes >= 0")

    server_data = _section(data, "server", _fields(ServerConfig))
    for key, names in (
        ("base_url", ("SPECRT_VLLM_BASE_URL",)),
        ("model", ("SPECRT_MODEL",)),
        ("tool_call_parser", ("SPECRT_TOOL_CALL_PARSER", "SPECRT_PARSER")),
        ("metrics_url", ("SPECRT_VLLM_METRICS_URL",)),
    ):
        for name in names:
            if env.get(name):
                server_data[key] = env[name]
                break
    server = ServerConfig(**server_data)

    raw_backend = data.get("backend", "openai")
    if isinstance(raw_backend, str):
        raw_backend = {"kind": raw_backend}
    backend_data = _section({"backend": raw_backend}, "backend", ("kind", "oracle"))
    oracle = OracleSettings(**_section(backend_data, "oracle", _fields(OracleSettings)))
    kind = backend_override or backend_data.get("kind", "openai")
    if kind not in ("openai", "oracle"):
        raise ConfigError(f"backend.kind must be openai or oracle, got {kind!r}")
    backend = BackendConfig(kind, oracle)
    if kind == "oracle":
        server = replace(server, model=ORACLE_MODEL, tool_call_parser=ORACLE_PARSER)

    workload_data = _section(data, "workload", ("name", "data_seed", "tasks"))
    if workload_data.get("name", WORKLOAD) != WORKLOAD:
        raise ConfigError(f"workload.name: only {WORKLOAD!r} exists in Phase 1")
    tasks_raw = workload_data.get("tasks", "all")
    if tasks_raw == "all":
        selection = TaskSelection()
    elif isinstance(tasks_raw, Mapping) and set(tasks_raw) == {"per_template"}:
        selection = TaskSelection("per_template", per_template=int(tasks_raw["per_template"]))
    elif isinstance(tasks_raw, Mapping) and set(tasks_raw) == {"ids"}:
        selection = TaskSelection("ids", ids=tuple(str(i) for i in tasks_raw["ids"]))
    else:
        raise ConfigError("workload.tasks: use 'all', {per_template: N} or {ids: [...]}")
    workload = WorkloadConfig(WORKLOAD, int(workload_data.get("data_seed", 0)), selection)

    arms_raw = data.get("arms") or [{"name": "serial"}]
    arms = []
    for index, arm in enumerate(arms_raw):
        arm_data = _section({"arm": arm}, "arm", _fields(ArmConfig))
        if "name" not in arm_data:
            raise ConfigError(f"arms[{index}]: missing name")
        arms.append(ArmConfig(**arm_data))
    if len({a.name for a in arms}) != len(arms):
        raise ConfigError("arms: names must be unique")

    profiles_raw = data.get("latency_profiles") or [{"name": "default"}]
    profiles = []
    for index, raw in enumerate(profiles_raw):
        where = f"latency_profiles[{index}]"
        profile_data = _section({where: raw}, where, ("name", "scale", "overrides"))
        if "name" not in profile_data:
            raise ConfigError(f"{where}: missing name")
        overrides = {
            str(tool): _profile_from_dict(spec, f"{where}.overrides.{tool}")
            for tool, spec in (profile_data.get("overrides") or {}).items()
        }
        try:
            profile = LatencyProfileConfig(
                str(profile_data["name"]), float(profile_data.get("scale", 1.0)), overrides
            )
            profile.plan("check", ())  # validates the scale
        except ValueError as exc:
            raise ConfigError(f"{where}: {exc}") from exc
        profiles.append(profile)
    if len({p.name for p in profiles}) != len(profiles):
        raise ConfigError("latency_profiles: names must be unique")
    tool_names = {spec.name for spec in build_registry()} | {"*"}
    for profile in profiles:
        bad = sorted(set(profile.overrides) - tool_names)
        if bad:
            raise ConfigError(f"latency profile {profile.name!r}: unknown tools {bad}")

    meta_data = _section(data, "cassette_meta", _fields(CassetteMetaConfig))
    for key, name in (
        ("revision", "SPECRT_MODEL_REVISION"),
        ("dtype", "SPECRT_DTYPE"),
        ("gpu", "SPECRT_GPU_NAME"),
        ("vllm_version", "SPECRT_VLLM_VERSION"),
    ):
        if env.get(name):
            meta_data[key] = env[name]
    return BenchConfig(
        run,
        server,
        backend,
        workload,
        tuple(arms),
        tuple(profiles),
        CassetteMetaConfig(**meta_data),
    )


def load_config(
    path: Path, *, env: Mapping[str, str] | None = None, backend_override: str | None = None
) -> BenchConfig:
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    return parse_config(data, env=env, backend_override=backend_override)


# --- Episode expansion -------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeSpec:
    key: str
    arm: ArmConfig
    profile: LatencyProfileConfig
    task: Task
    repeat: int
    warmup: bool = False


def select_tasks(workload: WorkloadConfig) -> list[Task]:
    tasks = generate_tasks(workload.data_seed)
    selection = workload.tasks
    if selection.mode == "all":
        return tasks
    if selection.mode == "per_template":
        taken: dict[str, int] = {}
        chosen = []
        for task in tasks:
            if taken.get(task.template, 0) < selection.per_template:
                taken[task.template] = taken.get(task.template, 0) + 1
                chosen.append(task)
        return chosen
    by_id = {task.task_id: task for task in tasks}
    missing = [i for i in selection.ids if i not in by_id]
    if missing:
        raise ConfigError(f"workload.tasks.ids: unknown task ids {missing}")
    return [by_id[i] for i in selection.ids]


def arm_identity(
    config: BenchConfig, arm: ArmConfig, profile: LatencyProfileConfig
) -> dict[str, Any]:
    """Everything about an arm that makes its episodes different (see module docstring)."""
    return {
        "arm": arm.name,
        "loop": asdict(arm.loop_config(config.server.model)),
        "tool_call_parser": config.server.tool_call_parser,
        "backend": config.backend.identity(),
        "workload": config.workload.name,
        "data_seed": config.workload.data_seed,
        "concurrency": config.run.concurrency,
        "latency": profile.to_dict(),
    }


def episode_key(
    identity: Mapping[str, Any],
    task_id: str,
    repeat: int,
    src_sha256: str,
    extra: Mapping[str, Any] | None = None,
) -> str:
    parts: list[Any] = [identity, task_id, repeat, src_sha256]
    if extra is not None:
        parts.append(extra)
    return hashlib.sha256(canonical_json(parts).encode("utf-8")).hexdigest()


def expand(config: BenchConfig, src_sha256: str) -> list[EpisodeSpec]:
    """All benchmark episodes, ordered arm -> latency profile -> repeat -> task, so a
    partially finished run has covered every task once before any repeat."""
    tasks = select_tasks(config.workload)
    episodes = []
    for arm in config.arms:
        for profile in config.latency_profiles:
            identity = arm_identity(config, arm, profile)
            for repeat in range(config.run.repeats):
                for task in tasks:
                    key = episode_key(identity, task.task_id, repeat, src_sha256)
                    episodes.append(EpisodeSpec(key, arm, profile, task, repeat))
    return episodes


def warmup_specs(
    config: BenchConfig, pending: Sequence[EpisodeSpec], src_sha256: str, nonce: str
) -> list[EpisodeSpec]:
    """`warmup_episodes` per job, copying the first pending episodes (cyclically)."""
    if not pending:
        return []
    specs = []
    for index in range(config.run.warmup_episodes):
        base = pending[index % len(pending)]
        identity = arm_identity(config, base.arm, base.profile)
        extra = {"warmup": nonce, "index": index}
        key = episode_key(identity, base.task.task_id, base.repeat, src_sha256, extra)
        specs.append(replace(base, key=key, warmup=True))
    return specs


def p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


# --- Run directory helpers ---------------------------------------------------------------


def repair_torn_tail(path: Path) -> int:
    """Truncate a last line that has no newline (a write cut off by SIGKILL).
    Returns the number of bytes dropped."""
    if not path.exists():
        return 0
    size = path.stat().st_size
    if size == 0:
        return 0
    with path.open("rb+") as file:
        file.seek(size - 1)
        if file.read(1) == b"\n":
            return 0
        position = size
        block = 64 * 1024
        cut = 0
        while position > 0:
            start = max(0, position - block)
            file.seek(start)
            data = file.read(position - start)
            newline = data.rfind(b"\n")
            if newline >= 0:
                cut = start + newline + 1
                break
            position = start
        file.truncate(cut)
        file.flush()
        os.fsync(file.fileno())
    return size - cut


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Parsed lines and the number of unparsable lines (skipped)."""
    if not path.exists():
        return [], 0
    rows, bad = [], 0
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(row, dict):
                rows.append(row)
            else:
                bad += 1
    return rows, bad


def drop_incomplete_lines(path: Path, completed: set[str]) -> int:
    """Rewrite `path` without the lines of episodes that have no summary line.
    Returns the number of lines dropped (0: the file is left untouched)."""
    if not path.exists():
        return 0
    dropped = 0
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                key = json.loads(line).get("episode_key")
            except (ValueError, AttributeError):
                key = None
            if key not in completed:
                dropped += 1
    if not dropped:
        return 0
    tmp = path.with_name(path.name + ".tmp")
    with (
        path.open(encoding="utf-8") as source,
        tmp.open("w", encoding="utf-8", newline="\n") as target,
    ):
        for line in source:
            try:
                key = json.loads(line).get("episode_key")
            except (ValueError, AttributeError):
                continue
            if key in completed:
                target.write(line if line.endswith("\n") else line + "\n")
        target.flush()
        os.fsync(target.fileno())
    os.replace(tmp, path)
    return dropped


def _package_versions() -> dict[str, str | None]:
    names = (
        "specrt",
        "openai",
        "httpx",
        "pydantic",
        "pydantic-settings",
        "opentelemetry-sdk",
        "opentelemetry-api",
        "opentelemetry-exporter-otlp-proto-grpc",
        "pyyaml",
        "vllm",
        "torch",
        "transformers",
    )
    found: dict[str, str | None] = {}
    for name in names:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def _nvidia_smi(*args: str) -> tuple[str | None, str | None]:
    try:
        done = subprocess.run(
            ["nvidia-smi", *args], capture_output=True, text=True, timeout=20, check=True
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return done.stdout, None


async def reset_prefix_cache(
    http: httpx.AsyncClient, root_url: str, *, timeout_s: float = 30.0
) -> dict[str, Any]:
    """POST <root>/reset_prefix_cache. `ok` is true only for a 2xx answer."""
    url = root_url.rstrip("/") + "/reset_prefix_cache"
    try:
        response = await http.post(url, timeout=timeout_s)
    except httpx.HTTPError as exc:
        return {"url": url, "ok": False, "status": None, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "url": url,
        "ok": 200 <= response.status_code < 300,
        "status": response.status_code,
        "body": response.text[:500],
    }


def is_connection_failure(exc: BaseException) -> bool:
    """True if the failure means the server is unreachable or unavailable, as opposed
    to a request or stream the server answered badly."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, openai.APIConnectionError):  # includes APITimeoutError
            return True
        if isinstance(current, openai.APIStatusError) and current.status_code in (502, 503, 504):
            return True
        if isinstance(current, httpx.TransportError | ConnectionError):
            return True
        current = current.__cause__ or current.__context__
    return False


class _SpanCapture(SpanExporter):
    """Keeps the current episodes' spans.jsonl lines in memory (for cassette shapes)."""

    def __init__(self) -> None:
        self.index: EpisodeIndex | None = None
        self._lines: dict[str, list[dict[str, Any]]] = {}

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for span in spans:
            clock = None
            if self.index is not None and span.context is not None:
                clock = self.index.get(span.context.trace_id)
            line = span_to_line(span, clock)
            self._lines.setdefault(str(line["episode_key"]), []).append(line)
        return SpanExportResult.SUCCESS

    def pop(self, key: str) -> list[dict[str, Any]]:
        return self._lines.pop(key, [])

    def shutdown(self) -> None:
        self._lines.clear()


class _Outcome(enum.Enum):
    DONE = "done"
    CONNECTION = "connection_failure"
    ABANDONED = "abandoned"


class _Stopped(Exception):
    """The current episode was cancelled by a stop request."""


T = TypeVar("T")


# --- Runner ------------------------------------------------------------------------------


class BenchRunner:
    """Runs one job of a run. `run()` returns the process exit code."""

    def __init__(
        self,
        config: BenchConfig,
        run_dir: Path,
        *,
        run_id: str,
        deadline_s: float | None = None,
        max_episodes: int | None = None,
        client: Any | None = None,
        http_client: httpx.AsyncClient | None = None,
        install_signal_handlers: bool = True,
        argv: Sequence[str] | None = None,
        config_path: Path | None = None,
        echo: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.run_dir = run_dir
        self.run_id = run_id
        self.deadline_s = deadline_s
        self.max_episodes = max_episodes
        self._client = client
        self._http = http_client
        self._owns_http = http_client is None
        self._install_signals = install_signal_handlers
        self._argv = list(argv or [])
        self._config_path = config_path
        self._echo = echo or (lambda text: print(text, flush=True))
        self._stop = asyncio.Event()
        self._stop_reason: str | None = None
        self._current: asyncio.Future[Any] | None = None
        self._signal_count = 0
        self._restore: list[Callable[[], None]] = []
        self._start = time.monotonic()
        self.nonce = f"{time_ns()}-{os.getpid()}"
        self.registry: ToolRegistry = build_registry()
        self.tools = self.registry.openai_tools()
        self.tool_names = [spec.name for spec in self.registry]
        self._log_file: Any = None
        self.provenance: dict[str, Any] = {}

    # -- paths
    def path(self, name: str) -> Path:
        return self.run_dir / name

    # -- logging
    def log(self, event: str, **fields: Any) -> None:
        line = {"t_unix_ns": time_ns(), "event": event, "job": self.nonce, **fields}
        if self._log_file is None:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self._log_file = self.path("runner_log.jsonl").open("a", encoding="utf-8", newline="\n")
        self._log_file.write(json.dumps(line, default=str) + "\n")
        self._log_file.flush()

    # -- stop handling
    def request_stop(self, reason: str = "stop requested") -> None:
        """Ask the runner to stop (what SIGTERM does). Safe to call from the loop."""
        if not self._stop.is_set():
            self._stop_reason = reason
            self._stop.set()
            self.log("stop_requested", reason=reason)
            self._echo(f"stop requested ({reason}); finishing or abandoning the current episode")

    def _on_signal(self, signum: int) -> None:
        self._signal_count += 1
        name = signal.Signals(signum).name
        if self._signal_count == 1:
            self.request_stop(f"signal {name}")
        elif self._current is not None and not self._current.done():
            self.log("episode_cancel", reason=f"second signal {name}")
            self._current.cancel()

    def _install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self._on_signal, sig)
                self._restore.append(lambda s=sig: loop.remove_signal_handler(s))
            except (NotImplementedError, RuntimeError):
                # Windows: no add_signal_handler; wake the loop from the C handler.
                def handler(signum: int, frame: Any) -> None:
                    loop.call_soon_threadsafe(self._on_signal, signum)

                try:
                    previous = signal.signal(sig, handler)
                except ValueError:  # not the main thread
                    continue
                self._restore.append(lambda s=sig, p=previous: signal.signal(s, p))

    async def _guarded(self, coro: Coroutine[Any, Any, T]) -> T:
        """Run one episode; on a stop request, wait `sigterm_grace_s`, then cancel."""
        task: asyncio.Task[T] = asyncio.ensure_future(coro)
        self._current = task
        stop_wait = asyncio.ensure_future(self._stop.wait())
        try:
            done, _ = await asyncio.wait({task, stop_wait}, return_when=asyncio.FIRST_COMPLETED)
            if task not in done:
                grace = self.config.run.sigterm_grace_s
                self.log("grace_period", seconds=grace)
                done, _ = await asyncio.wait({task}, timeout=grace)
                if task not in done:
                    task.cancel()
                    # Swallow the cancellation, or an error raised while cancelling.
                    with contextlib.suppress(BaseException):
                        await task
                    raise _Stopped(f"grace period of {grace}s expired")
            if task.cancelled():
                raise _Stopped("cancelled by a second signal")
            return task.result()
        except asyncio.CancelledError:
            task.cancel()
            raise
        finally:
            stop_wait.cancel()
            self._current = None

    async def _sleep_unless_stopped(self, seconds: float) -> None:
        if seconds <= 0:
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop.wait(), timeout=seconds)

    # -- run directory
    def _prepare_run_dir(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        repaired = {
            name: repair_torn_tail(self.path(name)) for name in (*JSONL_FILES, "runner_log.jsonl")
        }
        repaired = {name: n for name, n in repaired.items() if n}
        if repaired:
            self.log("repaired_torn_lines", bytes_dropped=repaired)
        resolved = self.config.to_dict()
        stored_path = self.path("config.yaml")
        if stored_path.exists():
            stored = yaml.safe_load(stored_path.read_text(encoding="utf-8")) or {}
            if identity_view(stored) != identity_view(resolved):
                raise ConfigError(
                    f"{stored_path} differs from this config in fields that define the "
                    "episodes; use a new --run-id (or the original config)"
                )
        else:
            text = yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True)
            stored_path.write_text(text, encoding="utf-8", newline="\n")

    def _completed(self) -> dict[str, dict[str, Any]]:
        rows, bad = read_jsonl(self.path("episodes.jsonl"))
        if bad:
            self.log("unparsable_summary_lines", count=bad)
        return {str(row["episode_key"]): row for row in rows if "episode_key" in row}

    def _drop_incomplete(self, completed: set[str]) -> None:
        dropped = {
            name: drop_incomplete_lines(self.path(name), completed)
            for name in ("spans.jsonl", "chunks.jsonl", "vllm_metrics.jsonl")
        }
        cassettes = self.path("cassettes")
        removed = 0
        if cassettes.is_dir():
            for item in cassettes.iterdir():
                stem = item.name.removesuffix(".tmp").removesuffix(".json")
                if item.name.endswith(".tmp") or stem not in completed:
                    item.unlink()
                    removed += 1
        dropped = {name: n for name, n in dropped.items() if n}
        if dropped or removed:
            self.log("dropped_incomplete_episode_lines", lines=dropped, cassettes=removed)

    async def _server_info(self) -> dict[str, Any]:
        if self.config.backend.kind != "openai":
            return {"skipped": f"{self.config.backend.kind} backend"}
        assert self._http is not None
        info: dict[str, Any] = {}
        server = self.config.server
        for key, url in (
            ("models", server.base_url.rstrip("/") + "/models"),
            ("version", server.root_url + "/version"),
        ):
            try:
                response = await self._http.get(url, timeout=10)
                response.raise_for_status()
                info[key] = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                info[key] = None
                info[f"{key}_error"] = f"{type(exc).__name__}: {exc}"
        return info

    def _cassette_meta(self, server_info: Mapping[str, Any]) -> CassetteMetaConfig:
        meta = self.config.cassette_meta
        if self.config.backend.kind != "openai":
            return meta
        if meta.gpu is None:
            names, _ = _nvidia_smi("--query-gpu=name", "--format=csv,noheader")
            if names and names.strip():
                meta = replace(meta, gpu=names.strip().splitlines()[0].strip())
        served = server_info.get("version")
        if meta.vllm_version is None and isinstance(served, Mapping) and served.get("version"):
            meta = replace(meta, vllm_version=str(served["version"]))
        return meta

    async def _write_env(self, server_info: Mapping[str, Any]) -> None:
        path = self.path("env.json")
        src = self.provenance.get("src_sha256")
        if path.exists():
            stored = json.loads(path.read_text(encoding="utf-8"))
            stored_src = (stored.get("source") or {}).get("src_sha256")
            if stored_src != src:
                raise ConfigError(
                    f"src/ changed since this run started (env.json src_sha256 {stored_src}, "
                    f"now {src}); use a new --run-id"
                )
            return
        smi, smi_error = _nvidia_smi()
        env = {
            "run_id": self.run_id,
            "created_unix_ns": time_ns(),
            "argv": self._argv,
            "config_path": None if self._config_path is None else str(self._config_path),
            "backend": self.config.backend.kind,
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "hostname": platform.node(),
            "packages": _package_versions(),
            "nvidia_smi": smi,
            "nvidia_smi_error": smi_error,
            "source": self.provenance,
            "server": {
                "base_url": self.config.server.base_url,
                "model": self.config.server.model,
                "tool_call_parser": self.config.server.tool_call_parser,
                **server_info,
            },
            "cassette_meta": asdict(self._meta),
        }
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(env, indent=2, default=str), encoding="utf-8", newline="\n")
        os.replace(tmp, path)

    # -- main loop
    async def run(self) -> int:
        try:
            return await self._run()
        except ConfigError as exc:
            self._echo(f"config error: {exc}")
            self.log("config_error", error=str(exc))
            return EXIT_CONFIG
        except BaseException as exc:
            self.log("crashed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if self._log_file is not None:
                self._log_file.close()
                self._log_file = None

    async def _run(self) -> int:
        self._start = time.monotonic()
        self._prepare_run_dir()
        self.provenance = source_provenance(REPO_ROOT)
        src_sha = self.provenance.get("src_sha256")
        if not src_sha:
            raise ConfigError(f"cannot hash {REPO_ROOT / 'src'}; episode keys need it")
        self.git_sha = provenance_label(self.provenance)
        if self._http is None:
            self._http = httpx.AsyncClient()
        try:
            server_info = await self._server_info()
            self._meta = self._cassette_meta(server_info)
            await self._write_env(server_info)
            completed = self._completed()
            self._drop_incomplete(set(completed))
            episodes = expand(self.config, src_sha)
            pending = [e for e in episodes if e.key not in completed]
            n_done = len(episodes) - len(pending)
            if self.max_episodes is not None:
                pending = pending[: self.max_episodes]
            self.log(
                "job_start",
                pid=os.getpid(),
                argv=self._argv,
                run_id=self.run_id,
                total=len(episodes),
                completed=n_done,
                pending=len(pending),
                deadline_s=self.deadline_s,
                src_sha256=src_sha,
                server=server_info,
            )
            self._echo(
                f"run {self.run_id}: {len(episodes)} episodes, {n_done} complete, "
                f"{len(pending)} to run in this job -> {self.run_dir}"
            )
            if not pending:
                self.log("job_end", exit_code=EXIT_OK, reason="nothing pending")
                return EXIT_OK
            durations = [
                float(row["e2e_s"])
                for row in completed.values()
                if isinstance(row.get("e2e_s"), int | float)
            ]
            queue = [*warmup_specs(self.config, pending, src_sha, self.nonce), *pending]
            code = await self._run_queue(queue, durations)
            self.log("job_end", exit_code=code, reason=self._stop_reason)
            return code
        finally:
            if self._owns_http and self._http is not None:
                await self._http.aclose()

    def _make_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self.config.backend.kind == "oracle":
            return OracleClient(
                generate_tasks(self.config.workload.data_seed), self.config.backend.oracle
            )
        server = self.config.server
        # max_retries=0: SDK retries would hide failures and add unmeasured time.
        return openai.AsyncOpenAI(
            base_url=server.base_url,
            api_key=server.api_key,
            timeout=server.request_timeout_s,
            max_retries=0,
        )

    async def _run_queue(self, queue: list[EpisodeSpec], durations: list[float]) -> int:
        config = self.config
        capture = _SpanCapture() if config.run.record_cassettes else None
        telemetry = Telemetry(
            run_id=self.run_id,
            spans_path=self.path("spans.jsonl"),
            otlp_endpoint=config.run.otlp_endpoint,
            extra_exporters=() if capture is None else (capture,),
        )
        if capture is not None:
            capture.index = telemetry.index
        metrics_url = config.server.metrics_url
        if metrics_url is None and config.backend.kind == "openai":
            metrics_url = config.server.root_url + "/metrics"
        scraper = (
            None if metrics_url is None else VllmMetricsScraper(metrics_url, client=self._http)
        )
        client = self._make_client()
        owns_client = self._client is None
        self._telemetry, self._capture, self._scraper = telemetry, capture, scraper
        if self._install_signals:
            self._install_signal_handlers()
        try:
            with (
                ChunkLog(self.path("chunks.jsonl")) as chunk_log,
                self.path("vllm_metrics.jsonl").open("a", encoding="utf-8", newline="\n") as mfile,
                self.path("episodes.jsonl").open("a", encoding="utf-8", newline="\n") as efile,
            ):
                self._chunk_log, self._metrics_file, self._episodes_file = chunk_log, mfile, efile
                return await self._loop(queue, durations, client)
        finally:
            for restore in reversed(self._restore):
                restore()
            self._restore.clear()
            telemetry.shutdown()
            if owns_client:
                await client.close()

    async def _loop(self, queue: list[EpisodeSpec], durations: list[float], client: Any) -> int:
        config = self.config
        failures = 0
        previous_arm: str | None = None
        index = 0
        while index < len(queue):
            spec = queue[index]
            if self._stop.is_set():
                self._echo(f"stopped ({self._stop_reason}); exit {EXIT_REQUEUE} (requeue)")
                return EXIT_REQUEUE
            if self.deadline_s is not None:
                remaining = self.deadline_s - (time.monotonic() - self._start)
                estimate = p95(durations) if durations else config.run.initial_episode_estimate_s
                needed = estimate * config.run.deadline_factor
                if remaining <= needed:
                    self.log(
                        "deadline",
                        remaining_s=remaining,
                        p95_s=estimate,
                        needed_s=needed,
                        from_history=bool(durations),
                    )
                    self._echo(
                        f"deadline: {remaining:.1f}s left, next episode needs {needed:.1f}s; "
                        f"exit {EXIT_REQUEUE} (requeue)"
                    )
                    return EXIT_REQUEUE
            if previous_arm is not None and spec.arm.name != previous_arm:
                await self._reset_prefix_cache(previous_arm, spec.arm.name)
            previous_arm = spec.arm.name

            started = time.monotonic()
            outcome = await self._run_episode(spec, client)
            if outcome is _Outcome.ABANDONED:
                self._echo(f"abandoned {spec.task.task_id} ({self._stop_reason})")
                return EXIT_REQUEUE
            if outcome is _Outcome.CONNECTION:
                failures += 1
                if failures >= config.run.max_consecutive_connection_failures:
                    self.log("server_unreachable", consecutive_failures=failures)
                    self._echo(
                        f"server unreachable ({failures} connection failures in a row); "
                        f"exit {EXIT_SERVER_UNREACHABLE}"
                    )
                    return EXIT_SERVER_UNREACHABLE
                await self._sleep_unless_stopped(config.run.connection_retry_backoff_s)
                continue  # retry the same episode
            failures = 0
            durations.append(time.monotonic() - started)
            index += 1
        return EXIT_OK

    async def _reset_prefix_cache(self, previous: str, following: str) -> None:
        fields: dict[str, Any] = {"previous_arm": previous, "next_arm": following}
        if self.config.backend.kind != "openai":
            self.log("prefix_cache_reset", skipped=f"{self.config.backend.kind} backend", **fields)
            return
        if not self.config.server.reset_prefix_cache:
            self.log("prefix_cache_reset", skipped="disabled in config", **fields)
            return
        assert self._http is not None
        result = await reset_prefix_cache(self._http, self.config.server.root_url)
        if not result["ok"]:
            result["fallback"] = (
                "cache NOT reset; restart vLLM between arms (the runner does not restart it)"
            )
        self.log("prefix_cache_reset", **fields, **result)
        self._echo(f"prefix cache reset between arms: {'ok' if result['ok'] else 'NOT reset'}")

    def _episode_info(self, spec: EpisodeSpec) -> EpisodeInfo:
        config = self.config
        return EpisodeInfo(
            episode_key=spec.key,
            arm=spec.arm.name,
            workload=config.workload.name,
            task_id=spec.task.task_id,
            repeat=spec.repeat,
            seed=config.workload.data_seed,
            git_sha=self.git_sha,
            model=config.server.model,
            tool_call_parser=config.server.tool_call_parser,
            latency_profile=spec.profile.name,
            latency_scale=spec.profile.scale,
            concurrency_level=config.run.concurrency,
            warmup=spec.warmup,
        )

    async def _scrape(self) -> ScrapeResult | None:
        return None if self._scraper is None else await self._scraper.scrape()

    async def _run_episode(self, spec: EpisodeSpec, base_client: Any) -> _Outcome:
        config = self.config
        task = spec.task
        seed = config.workload.data_seed
        state, initial = generate_shop(seed), generate_shop(seed)
        plan = spec.profile.plan(
            latency_key(config.workload.name, task.task_id, spec.repeat, seed), self.tool_names
        )
        loop_config = spec.arm.loop_config(config.server.model)
        recorder = None
        if config.run.record_cassettes and not spec.warmup:
            meta = CassetteMeta(
                model=config.server.model,
                revision=self._meta.revision,
                dtype=self._meta.dtype,
                gpu=self._meta.gpu,
                vllm_version=self._meta.vllm_version,
                parser=config.server.tool_call_parser,
                synthetic=config.backend.kind == "oracle",
                workload=config.workload.name,
                task_id=task.task_id,
                data_seed=seed,
            )
            recorder = CassetteRecorder(spec.key, meta)
        self.log(
            "episode_start",
            episode_key=spec.key,
            task_id=task.task_id,
            arm=spec.arm.name,
            latency_profile=spec.profile.name,
            repeat=spec.repeat,
            warmup=spec.warmup,
        )
        before = await self._scrape()

        trace: EpisodeTrace = self._telemetry.episode(self._episode_info(spec))
        error: str | None = None
        try:
            client: Any = base_client
            executor: ToolExecutor
            if recorder is not None:
                client = RecordingClient(base_client, recorder, trace.origin_ns)
                executor = RecordingExecutor(self.registry, state, plan, recorder)
            else:
                executor = ToolExecutor(self.registry, state, plan)
            try:
                run: EpisodeRun = await self._guarded(
                    run_serial_episode(
                        client,
                        loop_config,
                        system_prompt=SYSTEM_PROMPT,
                        user_prompt=task.prompt,
                        tools=self.tools,
                        executor=executor,
                        episode_origin_ns=trace.origin_ns,
                        episode=trace,
                        registry=self.registry,
                    )
                )
                end_ns = perf_counter_ns()
            except EpisodeFailure as failure:
                end_ns = perf_counter_ns()
                if is_connection_failure(failure):
                    # No spans and no summary: the episode is retried with the same key.
                    self.log("connection_failure", episode_key=spec.key, error=str(failure))
                    self._echo(f"connection failure on {task.task_id}: {failure}")
                    return _Outcome.CONNECTION
                run, error = failure.run, str(failure)
            except _Stopped as stopped:
                self.log("episode_abandoned", episode_key=spec.key, reason=str(stopped))
                return _Outcome.ABANDONED

            check = (
                None
                if error is not None
                else check_success(task, initial, state, run.final_text or "")
            )
            n_turns = len(run.turns)
            n_tool_calls = sum(len(t.tool_calls) for t in run.turns)
            e2e_s = trace.finish(
                success=None if check is None else check.success,
                n_turns=n_turns,
                n_tool_calls=n_tool_calls,
                end_ns=end_ns,
                error=error,
            )
        except BaseException as exc:
            if not trace.finished:
                trace.abandon(f"{type(exc).__name__}: {exc}")
            raise

        # Everything below runs after the episode's end time was taken.
        for turn_index, chunks in enumerate(run.chunks):
            self._chunk_log.write_turn(spec.key, turn_index, chunks)
        after = await self._scrape()
        metrics = (
            EpisodeMetrics(None, None, None, False, ("metrics scraping disabled",))
            if self._scraper is None
            else episode_metrics(before, after, concurrency=config.run.concurrency)
        )
        self._metrics_file.write(json.dumps(metrics.to_json(spec.key)) + "\n")
        self._metrics_file.flush()
        if recorder is not None:
            shape = span_shape(self._capture.pop(spec.key)) if self._capture else None
            cassette = recorder.finish(final_text=run.final_text, span_shape=shape)
            cassette.save(self.path("cassettes") / f"{spec.key}.json")

        summary = self._summary(spec, run, check, error, n_turns, n_tool_calls, e2e_s, trace)
        self._episodes_file.write(json.dumps(summary, ensure_ascii=False) + "\n")
        self._episodes_file.flush()
        os.fsync(self._episodes_file.fileno())

        status = "ERROR" if error else ("PASS" if summary["success"] else "FAIL")
        tag = " [warmup]" if spec.warmup else ""
        self._echo(
            f"{status:5} {task.task_id} arm={spec.arm.name} latency={spec.profile.name} "
            f"r={spec.repeat}{tag}: {n_turns} turns, {n_tool_calls} calls, {e2e_s:.2f}s"
        )
        return _Outcome.DONE

    def _summary(
        self,
        spec: EpisodeSpec,
        run: EpisodeRun,
        check: Any,
        error: str | None,
        n_turns: int,
        n_tool_calls: int,
        e2e_s: float,
        trace: EpisodeTrace,
    ) -> dict[str, Any]:
        info = trace.info
        summary = {
            "episode_key": spec.key,
            "run_id": self.run_id,
            "arm": info.arm,
            "workload": info.workload,
            "task_id": info.task_id,
            "repeat": info.repeat,
            "seed": info.seed,
            "git_sha": info.git_sha,
            "model": info.model,
            "tool_call_parser": info.tool_call_parser,
            "latency_profile": info.latency_profile,
            "latency_scale": info.latency_scale,
            "concurrency_level": info.concurrency_level,
            "warmup": info.warmup,
            "success": False if check is None else bool(check.success),
            "reasons": None if check is None else list(check.reasons),
            "error": error,
            "stop_reason": None if run.stop_reason is None else str(run.stop_reason),
            "n_turns": n_turns,
            "n_tool_calls": n_tool_calls,
            "e2e_s": e2e_s,
            "wall_origin_ns": trace.wall_origin_ns,
            "turns": [
                {
                    "index": t.index,
                    "finish_reason": t.finish_reason,
                    "input_tokens": t.input_tokens,
                    "output_tokens": t.output_tokens,
                    "cached_tokens": t.cached_tokens,
                    "tools": [[r.name, str(r.outcome)] for r in t.tool_results],
                    "start_s": t.start_s,
                    "llm_end_s": t.llm_end_s,
                    "end_s": t.end_s,
                }
                for t in run.turns
            ],
            "final_text": run.final_text,
        }
        assert tuple(summary) == SUMMARY_FIELDS
        return summary


# --- Cassette export ---------------------------------------------------------------------


def export_cassette(run_dir: Path, key: str, dest_dir: Path) -> Path:
    """Copy `cassettes/<key>.json` into `dest_dir` (for tests/replay/cassettes/), with its
    episodes.jsonl line as `<key>.episode.json` so the replay test can compare the
    recorded success. Returns the copied cassette path."""
    source = run_dir / "cassettes" / f"{key}.json"
    if not source.exists():
        raise FileNotFoundError(source)
    rows, _ = read_jsonl(run_dir / "episodes.jsonl")
    summary = next((row for row in rows if row.get("episode_key") == key), None)
    if summary is None:
        raise ValueError(f"{key} has no summary line in {run_dir / 'episodes.jsonl'}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / source.name
    shutil.copyfile(source, target)
    text = json.dumps(summary, indent=1, ensure_ascii=False) + "\n"
    (dest_dir / f"{key}.episode.json").write_text(text, encoding="utf-8", newline="\n")
    return target


# --- CLI ---------------------------------------------------------------------------------


def default_run_id(config: BenchConfig) -> str:
    return f"{config.run.name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bench.runner", description="Resumable benchmark runner (step 1.8)."
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--deadline-s", type=float, default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--run-id", default=None, help="reuse an id to resume that run")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--backend", choices=("openai", "oracle"), default=None)
    parser.add_argument(
        "--export-cassette",
        nargs=3,
        metavar=("RUN_DIR", "EPISODE_KEY", "DEST_DIR"),
        help="copy one recorded cassette (and its summary line) out of a run directory",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(args_list)
    if args.export_cassette:
        run_dir, key, dest = args.export_cassette
        print(export_cassette(Path(run_dir), key, Path(dest)))
        return EXIT_OK
    if args.config is None:
        print("--config is required", file=sys.stderr)
        return EXIT_CONFIG
    try:
        config = load_config(args.config, backend_override=args.backend)
    except (ConfigError, OSError, yaml.YAMLError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    run_id = args.run_id or default_run_id(config)
    runner = BenchRunner(
        config,
        args.results_dir / run_id,
        run_id=run_id,
        deadline_s=args.deadline_s,
        max_episodes=args.max_episodes,
        argv=args_list,
        config_path=args.config,
    )
    return asyncio.run(runner.run())


if __name__ == "__main__":
    sys.exit(main())
