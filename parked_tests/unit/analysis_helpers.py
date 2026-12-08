"""Builds ADR 0006 run directories from real instrumented episodes (no GPU, no network).

Each episode runs the real serial loop with real telemetry (`Telemetry` -> spans.jsonl,
`ChunkLog` -> chunks.jsonl) against an oracle fake model that solves ShopDesk tasks,
two reference calls per turn, with each call's arguments streamed in several fragments
and a busy-wait before every chunk and inside every tool, so all intervals are non-zero.
episodes.jsonl, vllm_metrics.jsonl, config.yaml and env.json are written here, in the
ADR 0006 shapes, because the runner (step 1.8) is built separately.

Also used to build hand-made span and chunk lines for small exact examples.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from typing import Any

from openai.types.chat import ChatCompletionChunk

from specrt.llm.chunklog import ChunkLog
from specrt.loop.serial import LoopConfig, run_serial_episode
from specrt.telemetry.tracing import EpisodeInfo, Telemetry
from specrt.tools.domains.shopdesk import (
    SYSTEM_PROMPT,
    WORKLOAD,
    Task,
    build_registry,
    check_success,
    generate_shop,
    generate_tasks,
)
from specrt.tools.latency import LatencyPlan
from specrt.tools.registry import ToolExecutor

US = 1_000


def spin(ns: int) -> None:
    """Busy-wait: asyncio.sleep is ~15 ms coarse on Windows."""
    end = perf_counter_ns() + ns
    while perf_counter_ns() < end:
        pass


def chunk(delta=None, finish=None, usage=None) -> ChatCompletionChunk:
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return ChatCompletionChunk.model_validate(
        {"id": "x", "model": "m", "created": 1, "object": "chat.completion.chunk",
         "choices": choices, "usage": usage}
    )  # fmt: skip


class SpinStream:
    def __init__(self, chunks, gap_ns):
        self.chunks, self.gap_ns = chunks, gap_ns

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return None

    async def __aiter__(self):
        for item in self.chunks:
            spin(self.gap_ns)
            yield item


class OracleModel:
    """Plays a task's reference calls two per turn, then answers with its facts.
    `report_cached=False` leaves `prompt_tokens_details` out of usage."""

    def __init__(self, task: Task, *, report_cached: bool = True, gap_ns: int = 200 * US):
        self.task, self.report_cached, self.gap_ns = task, report_cached, gap_ns
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        messages = kwargs["messages"]
        done = sum(1 for m in messages if m["role"] == "tool")
        turn = sum(1 for m in messages if m["role"] == "assistant")
        usage: dict[str, Any] = {
            "prompt_tokens": 300 + 50 * turn,
            "completion_tokens": 20,
            "total_tokens": 320 + 50 * turn,
        }
        if self.report_cached:
            usage["prompt_tokens_details"] = {"cached_tokens": 0 if turn == 0 else 256 + 32 * turn}
        calls = self.task.reference_calls[done : done + 2]
        chunks = [chunk({"role": "assistant"})]
        if calls:
            for index, call in enumerate(calls):
                arguments = json.dumps(call.arguments)
                head = {"index": index, "id": f"call{done + index}",
                        "function": {"name": call.name, "arguments": ""}}  # fmt: skip
                chunks.append(chunk({"tool_calls": [head]}))
                cut = [0, len(arguments) // 3, 2 * len(arguments) // 3, len(arguments)]
                for a, b in zip(cut, cut[1:], strict=False):
                    part = {"index": index, "function": {"arguments": arguments[a:b]}}
                    chunks.append(chunk({"tool_calls": [part]}))
            chunks.append(chunk({}, "tool_calls"))
        else:
            answer = "Here you go: " + "; ".join(g[0] for g in self.task.required_facts)
            chunks += [chunk({"content": answer[:10]}), chunk({"content": answer[10:]}),
                       chunk({}, "stop")]  # fmt: skip
        return SpinStream([*chunks, chunk(usage=usage)], self.gap_ns)


async def tool_sleep(seconds: float) -> None:
    spin(500 * US)  # stands in for the injected latency
    await asyncio.sleep(0)


@dataclass(frozen=True)
class EpisodePlan:
    task: Task
    repeat: int = 0
    warmup: bool = False
    complete: bool = True  # False: spans and chunks but no summary line
    retried: bool = False  # an abandoned attempt (spans + chunks) precedes the completed one
    report_cached: bool = True


def default_plans() -> list[EpisodePlan]:
    tasks = generate_tasks(0)
    by_template: dict[str, Task] = {}
    for task in tasks:
        by_template.setdefault(task.template, task)
    picked = list(by_template.values())
    return [
        EpisodePlan(picked[0], warmup=True),
        EpisodePlan(picked[0]),
        EpisodePlan(picked[1], retried=True),
        EpisodePlan(picked[2], report_cached=False),
        EpisodePlan(picked[3], complete=False),
        EpisodePlan(picked[4]),
    ]


def episode_key(run_id: str, plan: EpisodePlan) -> str:
    tag = "warmup" if plan.warmup else "ep"
    return f"{run_id}-{tag}-{plan.task.task_id}-{plan.repeat}"


def build_run_dir(
    root: Path, run_id: str = "run-a", plans: list[EpisodePlan] | None = None, arm: str = "serial"
) -> Path:
    """Write a run directory at `root` and return it."""
    root.mkdir(parents=True, exist_ok=True)
    registry = build_registry()
    (root / "config.yaml").write_text(f"run_id: {run_id}\narm: {arm}\n", encoding="utf-8")
    (root / "env.json").write_text(json.dumps({"source": {"synthetic": True}}), encoding="utf-8")
    with (
        Telemetry(run_id=run_id, spans_path=root / "spans.jsonl") as telemetry,
        ChunkLog(root / "chunks.jsonl") as chunk_log,
        (root / "episodes.jsonl").open("a", encoding="utf-8", newline="\n") as episodes,
        (root / "vllm_metrics.jsonl").open("a", encoding="utf-8", newline="\n") as metrics,
    ):
        for plan in plans if plans is not None else default_plans():
            key = episode_key(run_id, plan)
            for attempt in range(2 if plan.retried else 1):
                final_attempt = attempt == (1 if plan.retried else 0)
                summary = _run_episode(telemetry, chunk_log, registry, run_id, arm, key, plan,
                                       abandon=not final_attempt)  # fmt: skip
                if final_attempt and plan.complete:
                    delta = {"vllm:prompt_tokens_total": float(sum(
                        t["input_tokens"] or 0 for t in summary["turns"]))}  # fmt: skip
                    metrics.write(json.dumps({"episode_key": key, "before": None, "after": None,
                                              "delta": delta, "valid_for_episode": True,
                                              "error": None}) + "\n")  # fmt: skip
                    episodes.write(json.dumps(summary) + "\n")
                    episodes.flush()
    return root


def _run_episode(telemetry, chunk_log, registry, run_id, arm, key, plan, *, abandon):
    info = EpisodeInfo(
        episode_key=key, arm=arm, workload=WORKLOAD, task_id=plan.task.task_id,
        repeat=plan.repeat, seed=0, git_sha="test", model="m", tool_call_parser="hermes",
        latency_profile="default", latency_scale=1.0, concurrency_level=1, warmup=plan.warmup,
    )  # fmt: skip
    episode = telemetry.episode(info)
    state = generate_shop(0)
    executor = ToolExecutor(registry, state, LatencyPlan(key), sleep=tool_sleep)
    run = asyncio.run(
        run_serial_episode(
            OracleModel(plan.task, report_cached=plan.report_cached),
            LoopConfig(model="m"),
            system_prompt=SYSTEM_PROMPT,
            user_prompt=plan.task.prompt,
            tools=registry.openai_tools(),
            executor=executor,
            episode_origin_ns=episode.origin_ns,
            episode=episode,
            registry=registry,
        )
    )
    end_ns = perf_counter_ns()
    n_calls = sum(len(t.tool_calls) for t in run.turns)
    if abandon:
        episode.abandon("stopped", end_ns=end_ns)
        e2e = (end_ns - episode.origin_ns) / 1e9
    else:
        e2e = episode.finish(end_ns=end_ns, success=True, n_turns=len(run.turns),
                             n_tool_calls=n_calls)  # fmt: skip
    for turn_index, chunks in enumerate(run.chunks):
        chunk_log.write_turn(key, turn_index, chunks)
    check = check_success(plan.task, generate_shop(0), state, run.final_text or "")
    return {
        "episode_key": key, "run_id": run_id, "arm": arm, "workload": WORKLOAD,
        "task_id": plan.task.task_id, "repeat": plan.repeat, "seed": 0, "git_sha": "test",
        "model": "m", "tool_call_parser": "hermes", "latency_profile": "default",
        "latency_scale": 1.0, "concurrency_level": 1, "warmup": plan.warmup,
        "success": check.success, "reasons": list(check.reasons), "error": None,
        "stop_reason": str(run.stop_reason), "n_turns": len(run.turns), "n_tool_calls": n_calls,
        "e2e_s": e2e, "wall_origin_ns": episode.wall_origin_ns,
        "turns": [
            {"index": t.index, "finish_reason": t.finish_reason, "input_tokens": t.input_tokens,
             "output_tokens": t.output_tokens, "cached_tokens": t.cached_tokens,
             "tools": [[r.name, str(r.outcome)] for r in t.tool_results],
             "start_s": t.start_s, "llm_end_s": t.llm_end_s, "end_s": t.end_s}
            for t in run.turns
        ],
        "final_text": run.final_text,
    }  # fmt: skip


# --- hand-built lines -------------------------------------------------------------------


def span_line(name, start, end, span_id, parent=None, attributes=None, *, episode="e1",
              trace="t1", kind="INTERNAL"):  # fmt: skip
    return {
        "name": name, "kind": kind, "trace_id": trace, "span_id": span_id,
        "parent_span_id": parent, "episode_key": episode, "t_start_ns": start, "t_end_ns": end,
        "start_unix_ns": start, "end_unix_ns": end, "status": "UNSET",
        "attributes": attributes or {}, "events": [], "resource": {},
    }  # fmt: skip


def tool_delta_chunk(*parts, content=None):
    """parts: (index, name or None, arguments fragment or None)."""
    calls = []
    for index, name, arguments in parts:
        function = {}
        if name is not None:
            function["name"] = name
        if arguments is not None:
            function["arguments"] = arguments
        calls.append({"index": index, "function": function})
    delta: dict[str, Any] = {"tool_calls": calls} if calls else {}
    if content is not None:
        delta["content"] = content
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}


def chunk_line(turn_index, chunk_index, t_ns, raw, episode="e1"):
    return {"episode_key": episode, "turn_index": turn_index, "chunk_index": chunk_index,
            "t_ns": t_ns, "raw": raw}  # fmt: skip
