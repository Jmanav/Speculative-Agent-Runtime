"""LatencyProfile math and the fairness property (phases.md Phase 1 check 3)."""

import math
import os
import random
import statistics
import subprocess
import sys

import pytest

from specrt.tools.latency import (
    Z95,
    ConstLatency,
    EmpiricalLatency,
    LatencyPlan,
    LogNormalLatency,
    derive_seed,
    latency_key,
)

GET_ORDER = LogNormalLatency(100, 350)


def plan(task="t1", repeat=0, seed=42, **kwargs):
    return LatencyPlan(latency_key("shopdesk", task, repeat, seed), **kwargs)


def sequence(p, n=20, profile=GET_ORDER):
    return [p.sample_s("get_order", i, profile) for i in range(n)]


def test_lognormal_parameters_reproduce_the_fitted_quantiles():
    profile = LogNormalLatency(200, 2000)
    assert math.exp(profile.mu) == pytest.approx(200)
    assert math.exp(profile.mu + Z95 * profile.sigma) == pytest.approx(2000)


def test_lognormal_samples_match_quantiles_empirically():
    rng = random.Random(0)
    samples = sorted(LogNormalLatency(200, 2000).sample(rng) for _ in range(40_000))
    assert statistics.median(samples) == pytest.approx(200, rel=0.03)
    assert samples[int(0.95 * len(samples))] == pytest.approx(2000, rel=0.05)


def test_cap_truncates_the_tail_only():
    capped = LogNormalLatency(1190, 70_000, cap_ms=120_000)
    rng = random.Random(1)
    samples = [capped.sample(rng) for _ in range(20_000)]
    assert max(samples) == 120_000
    assert statistics.median(samples) == pytest.approx(1190, rel=0.05)


@pytest.mark.parametrize(
    "make",
    [
        lambda: LogNormalLatency(200, 200),
        lambda: LogNormalLatency(0, 10),
        lambda: LogNormalLatency(200, 2000, cap_ms=1000),
        lambda: ConstLatency(-1),
        lambda: ConstLatency(float("nan")),
        lambda: EmpiricalLatency(()),
        lambda: EmpiricalLatency((10.0, -5.0)),
        lambda: LatencyPlan("k", scale=-1),
    ],
)
def test_invalid_profiles_are_rejected(make):
    with pytest.raises(ValueError):
        make()


def test_const_and_empirical():
    rng = random.Random(0)
    assert ConstLatency(50).sample(rng) == 50
    observed = (10.0, 20.0, 400.0)
    assert {EmpiricalLatency(observed).sample(rng) for _ in range(200)} == set(observed)


def test_describe_labels():
    assert ConstLatency(50).describe() == "const(50ms)"
    assert GET_ORDER.describe() == "lognormal(p50=100ms,p95=350ms)"
    assert EmpiricalLatency((1.0, 2.0)).describe() == "empirical(n=2)"


def test_same_episode_identity_gives_identical_draws_in_any_arm():
    # The arm is not an input to latency_key, so two arms building their plan from
    # the same (workload, task, repeat, seed) must see the same sequence.
    serial_arm, eager_arm = plan(), plan()
    assert sequence(serial_arm) == sequence(eager_arm)


def test_draws_do_not_depend_on_sampling_order():
    # Concurrent dispatch (Phase 2) samples calls in a different order.
    p = plan()
    forward = sequence(p)
    backward = [p.sample_s("get_order", i, GET_ORDER) for i in reversed(range(20))][::-1]
    assert forward == backward


def test_different_repeat_task_or_seed_changes_draws():
    base = sequence(plan())
    assert sequence(plan(repeat=1)) != base
    assert sequence(plan(task="t2")) != base
    assert sequence(plan(seed=43)) != base


def test_scale_and_overrides():
    assert sequence(plan(scale=2.0)) == pytest.approx([2 * s for s in sequence(plan())])
    assert sequence(plan(scale=0.0)) == [0.0] * 20
    fixed = plan(overrides={"get_order": ConstLatency(250)})
    assert sequence(fixed) == [0.25] * 20


def test_seed_is_stable_across_processes():
    # Built-in hash() of a str changes with PYTHONHASHSEED; derive_seed must not.
    code = (
        "from specrt.tools.latency import derive_seed, latency_key;"
        "print(derive_seed(latency_key('shopdesk', 't1', 0, 42), 3))"
    )
    outputs = set()
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        run = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        outputs.add(int(run.stdout))
    assert outputs == {derive_seed(latency_key("shopdesk", "t1", 0, 42), 3)}
