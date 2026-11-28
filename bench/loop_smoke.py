"""Step 1.5 end-to-end smoke: a few ShopDesk tasks through the serial loop, live.

Not the benchmark runner (step 1.8): no resume, no deadline, no spans, no repeats.
It shows that the loop, the tools and the success checkers work against a real
vLLM server, and records per-turn token usage so the run can confirm that
`--enable-prompt-tokens-details` reports cached tokens.

Writes under <out>/loop/:
  episodes.jsonl  one line per task: check result, stop reason, per-turn usage and
                  timing, final answer and full transcript
  chunks.jsonl    raw stream chunks (ChunkLog format), keyed by task_id

Its success counts describe one smoke run of one model on one GPU. They are not
benchmark results and must not be published as numbers.

Usage:
  python -m bench.loop_smoke --base-url http://localhost:8000/v1 --model M --out DIR
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from openai import AsyncOpenAI

from specrt.llm.chunklog import ChunkLog
from specrt.loop.serial import EpisodeFailure, LoopConfig, run_serial_episode
from specrt.tools.domains.shopdesk import (
    SYSTEM_PROMPT,
    WORKLOAD,
    Task,
    build_registry,
    check_success,
    generate_shop,
    generate_tasks,
)
from specrt.tools.latency import LatencyPlan, latency_key
from specrt.tools.registry import ToolExecutor


def pick_tasks(tasks: list[Task], per_template: int) -> list[Task]:
    """The first `per_template` tasks of each template, in generation order."""
    taken: dict[str, int] = {}
    chosen = []
    for task in tasks:
        if taken.get(task.template, 0) < per_template:
            taken[task.template] = taken.get(task.template, 0) + 1
            chosen.append(task)
    return chosen


async def run_smoke(
    base_url: str,
    model: str,
    out_dir: Path,
    *,
    per_template: int = 1,
    latency_scale: float = 1.0,
    data_seed: int = 0,
    max_turns: int = 15,
) -> list[dict[str, Any]]:
    out = out_dir / "loop"
    out.mkdir(parents=True, exist_ok=True)
    client = AsyncOpenAI(base_url=base_url, api_key="EMPTY")
    registry = build_registry()
    tools = registry.openai_tools()
    config = LoopConfig(model=model, max_turns=max_turns)
    summaries = []

    with (
        ChunkLog(out / "chunks.jsonl") as chunk_log,
        (out / "episodes.jsonl").open("a", encoding="utf-8", newline="\n") as episodes,
    ):
        for task in pick_tasks(generate_tasks(data_seed), per_template):
            state = generate_shop(data_seed)
            plan = LatencyPlan(latency_key(WORKLOAD, task.task_id, 0, data_seed), latency_scale)
            executor = ToolExecutor(registry, state, plan)
            error = None
            origin_ns = perf_counter_ns()
            try:
                run = await run_serial_episode(
                    client,
                    config,
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=task.prompt,
                    tools=tools,
                    executor=executor,
                    episode_origin_ns=origin_ns,
                )
            except EpisodeFailure as failure:
                run, error = failure.run, str(failure)
            e2e_s = (perf_counter_ns() - origin_ns) / 1e9

            # Persist only after the episode, so file I/O never sits on the timed path.
            for turn_index, chunks in enumerate(run.chunks):
                chunk_log.write_turn(task.task_id, turn_index, chunks)
            check = (
                check_success(task, generate_shop(data_seed), state, run.final_text or "")
                if error is None
                else None
            )
            summary = {
                "task_id": task.task_id,
                "template": task.template,
                "prompt": task.prompt,
                "success": None if check is None else check.success,
                "reasons": None if check is None else list(check.reasons),
                "error": error,
                "stop_reason": None if run.stop_reason is None else str(run.stop_reason),
                "n_turns": len(run.turns),
                "n_tool_calls": sum(len(t.tool_calls) for t in run.turns),
                "reference_tool_calls": len(task.reference_calls),
                "e2e_s": e2e_s,
                "latency_scale": latency_scale,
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
                "messages": run.messages,
            }
            episodes.write(json.dumps(summary) + "\n")
            episodes.flush()
            summaries.append(summary)
            status = "ERROR" if error else ("PASS" if summary["success"] else "FAIL")
            print(
                f"{status:5} {task.task_id}: {summary['n_turns']} turns, "
                f"{summary['n_tool_calls']} tool calls "
                f"(reference {summary['reference_tool_calls']})"
            )

    await client.close()
    reported = [t["cached_tokens"] for s in summaries for t in s["turns"]]
    print(
        f"cached_tokens reported on {sum(v is not None for v in reported)}/{len(reported)} "
        "turns (None = not reported for that turn; vLLM 0.10.2 omits it on some "
        "cold-cache requests even with --enable-prompt-tokens-details)"
    )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-template", type=int, default=1)
    parser.add_argument("--latency-scale", type=float, default=1.0)
    args = parser.parse_args()
    asyncio.run(
        run_smoke(
            args.base_url,
            args.model,
            args.out,
            per_template=args.per_template,
            latency_scale=args.latency_scale,
        )
    )


if __name__ == "__main__":
    main()
