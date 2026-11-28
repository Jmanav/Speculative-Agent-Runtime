"""Step 1.9 CI replay test (Phase 1 check 6): no GPU, no network.

Every cassette `tests/replay/cassettes/*.json` is replayed through the unmodified
serial loop with a strict ReplayClient and a VerifyingExecutor that re-runs the tools
against fresh state, under a real Telemetry writing spans.jsonl to a temp dir. The
replay must give the recorded final answer and span tree shape, consume the whole
cassette, and reach the recorded success-checker result. Timing is not compared.

Adding a cassette: record with the runner (`record_cassettes: true`), then
`python -m bench.runner --export-cassette RUN_DIR EPISODE_KEY tests/replay/cassettes`.
That also writes `<key>.episode.json` (the episodes.jsonl line), which holds the
recorded `success`/`reasons`/`error`; without it, a synthetic (oracle) cassette must
succeed, and a real-model cassette is compared on answer and shape only.
"""

import asyncio
import json
from pathlib import Path

import pytest

from specrt.loop.serial import EpisodeFailure, LoopConfig, run_serial_episode
from specrt.replay import Cassette, CassettePlayer, ReplayClient, VerifyingExecutor, span_shape
from specrt.telemetry import EpisodeInfo, Telemetry
from specrt.tools.domains.shopdesk import (
    WORKLOAD,
    build_registry,
    check_success,
    generate_shop,
    generate_tasks,
)
from specrt.tools.latency import LatencyPlan, latency_key

CASSETTE_DIR = Path(__file__).parent / "cassettes"
CASSETTES = sorted(p for p in CASSETTE_DIR.glob("*.json") if not p.name.endswith(".episode.json"))


def test_at_least_one_cassette_is_committed():
    assert CASSETTES, f"no cassettes in {CASSETTE_DIR}"


@pytest.mark.parametrize("path", CASSETTES, ids=lambda p: p.stem[:12])
def test_cassette_replays_to_the_recorded_answer_and_span_shape(path, tmp_path):
    cassette = Cassette.load(path)
    meta = cassette.meta
    assert meta.workload == WORKLOAD and meta.task_id and meta.data_seed is not None
    assert cassette.expected.span_shape, "cassette has no recorded span shape"
    task = {t.task_id: t for t in generate_tasks(meta.data_seed)}[meta.task_id]
    first = cassette.first_request
    system, user = first["messages"][0], first["messages"][1]
    assert system["role"] == "system" and user == {"role": "user", "content": task.prompt}
    # max_turns is not part of the request; the loop default (15) is what the runner uses.
    config = LoopConfig(model=first["model"], temperature=first["temperature"], seed=first["seed"])

    registry = build_registry()
    player = CassettePlayer(cassette)
    state = generate_shop(meta.data_seed)
    plan = LatencyPlan(latency_key(WORKLOAD, meta.task_id, 0, meta.data_seed), scale=0.0)
    info = EpisodeInfo(
        episode_key=cassette.episode_key, arm="replay", workload=WORKLOAD,
        task_id=meta.task_id, repeat=0, seed=meta.data_seed, git_sha="replay",
        model=config.model, tool_call_parser=meta.parser or "", latency_profile="replay",
        latency_scale=0.0, concurrency_level=1,
    )  # fmt: skip
    spans_path = tmp_path / "spans.jsonl"
    error = None
    with Telemetry(run_id="replay", spans_path=spans_path) as telemetry:
        trace = telemetry.episode(info)
        try:
            run = asyncio.run(
                run_serial_episode(
                    ReplayClient(player), config,
                    system_prompt=system["content"], user_prompt=task.prompt,
                    tools=registry.openai_tools(),
                    executor=VerifyingExecutor(registry, state, plan, player),
                    episode_origin_ns=trace.origin_ns, episode=trace, registry=registry,
                )
            )  # fmt: skip
        except EpisodeFailure as failure:
            run, error = failure.run, str(failure)
        player.assert_exhausted()
        check = None if error else check_success(task, generate_shop(meta.data_seed), state,
                                                 run.final_text or "")  # fmt: skip
        trace.finish(
            success=None if check is None else check.success,
            n_turns=len(run.turns),
            n_tool_calls=sum(len(t.tool_calls) for t in run.turns),
            error=error,
        )

    assert run.final_text == cassette.expected.final_text
    lines = [json.loads(line) for line in spans_path.read_text(encoding="utf-8").splitlines()]
    assert span_shape(lines) == cassette.expected.span_shape

    sidecar = path.with_name(f"{path.stem}.episode.json")
    if sidecar.exists():
        recorded = json.loads(sidecar.read_text(encoding="utf-8"))
        assert recorded["episode_key"] == cassette.episode_key
        assert (error is None) is (recorded["error"] is None)
        assert (False if check is None else check.success) is recorded["success"]
        assert (None if check is None else list(check.reasons)) == recorded["reasons"]
        assert len(run.turns) == recorded["n_turns"]
    elif meta.synthetic:
        assert check is not None and check.success, check
