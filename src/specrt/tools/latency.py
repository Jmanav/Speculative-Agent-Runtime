"""Injected tool latency: profiles, seed derivation and the per-episode latency plan.

phases.md step 1.4.

Fairness property (Phase 1 check 3): the latency injected into a tool call depends
only on (workload, task_id, repeat, seed) and the call's ordinal in the episode.
It does not depend on:
- the arm, so every arm of a comparison sees the same latency draws;
- the git SHA, so a code change does not silently change the workload;
- the order in which calls are sampled, so concurrent or eager dispatch in later
  phases draws the same values as the serial loop;
- the Python process, so no built-in `hash()` (salted per process by PYTHONHASHSEED).

Each call gets its own RNG seeded from sha256(key, ordinal). Because all arms reuse
the same random numbers, differences between arms are not masked by latency noise
(the "common random numbers" variance-reduction technique).

Profiles take milliseconds and `sample` returns milliseconds. LatencyPlan.sample_s
applies the global latency_scale and converts to seconds.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from statistics import NormalDist

# z-score of the 95th percentile of a standard normal, about 1.6449.
Z95 = NormalDist().inv_cdf(0.95)


def _check_ms(value: float, what: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{what} must be a finite, non-negative number of ms, got {value!r}")


@dataclass(frozen=True)
class ConstLatency:
    """Always the same delay."""

    ms: float

    def __post_init__(self) -> None:
        _check_ms(self.ms, "ms")

    def sample(self, rng: random.Random) -> float:
        return self.ms

    def describe(self) -> str:
        return f"const({self.ms:g}ms)"


@dataclass(frozen=True)
class LogNormalLatency:
    """Log-normal delay fitted to a median and a 95th percentile.

    If X = exp(mu + sigma * Z) with Z standard normal, then
      median(X) = exp(mu)                  ->  mu = ln(p50)
      p95(X)    = exp(mu + Z95 * sigma)    ->  sigma = (ln(p95) - ln(p50)) / Z95

    Heavy tails get extreme fast (p50=1.19 s, p95=70 s puts p99.9 near 40 minutes),
    so `cap_ms` optionally truncates samples. The cap must be at or above p95,
    otherwise the profile would no longer match the quantiles it was fitted to.
    """

    p50_ms: float
    p95_ms: float
    cap_ms: float | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.p95_ms) and 0 < self.p50_ms < self.p95_ms):
            raise ValueError(f"need 0 < p50_ms < p95_ms, got {self.p50_ms!r}, {self.p95_ms!r}")
        if self.cap_ms is not None and not self.cap_ms >= self.p95_ms:
            raise ValueError(f"cap_ms ({self.cap_ms!r}) must be >= p95_ms ({self.p95_ms!r})")

    @property
    def mu(self) -> float:
        return math.log(self.p50_ms)

    @property
    def sigma(self) -> float:
        return (math.log(self.p95_ms) - math.log(self.p50_ms)) / Z95

    def sample(self, rng: random.Random) -> float:
        value = rng.lognormvariate(self.mu, self.sigma)
        return value if self.cap_ms is None else min(value, self.cap_ms)

    def describe(self) -> str:
        cap = "" if self.cap_ms is None else f",cap={self.cap_ms:g}ms"
        return f"lognormal(p50={self.p50_ms:g}ms,p95={self.p95_ms:g}ms{cap})"


@dataclass(frozen=True)
class EmpiricalLatency:
    """Resample uniformly from observed delays (for example, traces of a real API)."""

    samples_ms: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.samples_ms:
            raise ValueError("samples_ms must not be empty")
        for value in self.samples_ms:
            _check_ms(value, "each sample")

    def sample(self, rng: random.Random) -> float:
        return rng.choice(self.samples_ms)

    def describe(self) -> str:
        return f"empirical(n={len(self.samples_ms)})"


LatencyProfile = ConstLatency | LogNormalLatency | EmpiricalLatency


def latency_key(workload: str, task_id: str, repeat: int, seed: int) -> str:
    """Stable identity of an episode's latency draws. Deliberately excludes the arm and git SHA."""
    payload = json.dumps(
        {"workload": workload, "task_id": task_id, "repeat": repeat, "seed": seed},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def derive_seed(key: str, call_ordinal: int) -> int:
    """64-bit RNG seed for one call; identical in every process and on every platform."""
    digest = hashlib.sha256(f"{key}:{call_ordinal}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass(frozen=True)
class LatencyPlan:
    """Everything an episode needs to inject latency.

    key: from `latency_key(...)`.
    scale: global multiplier for latency sweeps (0 disables injection).
    overrides: per-tool profiles that replace a tool's default, for sweeps.
    """

    key: str
    scale: float = 1.0
    overrides: Mapping[str, LatencyProfile] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not math.isfinite(self.scale) or self.scale < 0:
            raise ValueError(f"scale must be finite and >= 0, got {self.scale!r}")

    def profile_for(self, tool: str, default: LatencyProfile) -> LatencyProfile:
        return self.overrides.get(tool, default)

    def sample_s(self, tool: str, call_ordinal: int, default: LatencyProfile) -> float:
        """Injected delay in seconds for the episode's `call_ordinal`-th model-emitted call."""
        rng = random.Random(derive_seed(self.key, call_ordinal))
        return self.profile_for(tool, default).sample(rng) * self.scale / 1000.0
