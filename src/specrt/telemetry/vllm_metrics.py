"""Scrape/parse vLLM /metrics; per-episode counter deltas.

phases.md step 1.6. The runner scrapes `/metrics` before and after every episode and
writes one `vllm_metrics.jsonl` line per episode (ADR 0006):

    {"episode_key", "before", "after", "delta", "valid_for_episode", "error"}

Five counters are kept. Their names were verified on vLLM 0.10.2 (docs/versions.md).
The deprecated `vllm:gpu_prefix_cache_*` duplicates are ignored. A counter is summed
over all its label sets (engine, model_name), so a multi-engine server still yields
one number per counter.

Deltas are only attributable to one episode when nothing else runs on the server, so
`valid_for_episode = (concurrency == 1)`, and additionally false when there is no delta
(a failed scrape, a missing counter, or a counter that went backwards because the
server restarted). A scrape failure never raises: it is recorded in `error`.

The parser is a small stdlib implementation of the Prometheus text exposition format
(version 0.0.4), because the lockfile has no Prometheus client. It handles comments,
labels with escaped values, optional timestamps, and `+Inf` / `-Inf` / `NaN` values.
Lines it cannot parse are skipped and counted; a missing counter is reported instead.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from time import time_ns
from typing import Any

import httpx

PROMPT_TOKENS = "vllm:prompt_tokens_total"
GENERATION_TOKENS = "vllm:generation_tokens_total"
PREFIX_CACHE_QUERIES = "vllm:prefix_cache_queries_total"
PREFIX_CACHE_HITS = "vllm:prefix_cache_hits_total"
NUM_PREEMPTIONS = "vllm:num_preemptions_total"

COUNTERS: tuple[str, ...] = (
    PROMPT_TOKENS,
    GENERATION_TOKENS,
    PREFIX_CACHE_QUERIES,
    PREFIX_CACHE_HITS,
    NUM_PREEMPTIONS,
)


@dataclass(frozen=True)
class Sample:
    name: str
    labels: Mapping[str, str]
    value: float
    timestamp_ms: int | None = None


@dataclass(frozen=True)
class ParseResult:
    samples: list[Sample]
    skipped_lines: int


class _LineError(ValueError):
    pass


_ESCAPES = {"\\": "\\", '"': '"', "n": "\n"}


def _parse_labels(text: str, pos: int) -> tuple[dict[str, str], int]:
    """Parse `{a="x",b="y"}` starting at text[pos] == "{". Returns labels, index after "}"."""
    labels: dict[str, str] = {}
    pos += 1
    while True:
        while pos < len(text) and text[pos] in " \t,":
            pos += 1
        if pos >= len(text):
            raise _LineError("unterminated label set")
        if text[pos] == "}":
            return labels, pos + 1
        eq = text.find("=", pos)
        if eq < 0:
            raise _LineError("label without '='")
        name = text[pos:eq].strip()
        pos = eq + 1
        while pos < len(text) and text[pos] in " \t":
            pos += 1
        if pos >= len(text) or text[pos] != '"':
            raise _LineError("label value is not quoted")
        pos += 1
        value: list[str] = []
        while True:
            if pos >= len(text):
                raise _LineError("unterminated label value")
            char = text[pos]
            if char == "\\":
                if pos + 1 >= len(text):
                    raise _LineError("dangling escape")
                escaped = text[pos + 1]
                value.append(_ESCAPES.get(escaped, "\\" + escaped))
                pos += 2
            elif char == '"':
                pos += 1
                break
            else:
                value.append(char)
                pos += 1
        if not name:
            raise _LineError("empty label name")
        labels[name] = "".join(value)


def _parse_value(token: str) -> float:
    # float() accepts "+Inf", "-Inf", "Inf", "NaN" case-insensitively, as the format needs.
    try:
        return float(token)
    except ValueError as exc:
        raise _LineError(f"bad sample value {token!r}") from exc


def parse_sample_line(line: str) -> Sample:
    """Parse one non-comment line: `name[{labels}] value [timestamp_ms]`."""
    stripped = line.strip()
    end = 0
    while end < len(stripped) and stripped[end] not in "{ \t":
        end += 1
    name = stripped[:end]
    if not name:
        raise _LineError("missing metric name")
    labels: dict[str, str] = {}
    rest = stripped[end:]
    if rest.startswith("{"):
        labels, after = _parse_labels(rest, 0)
        rest = rest[after:]
    parts = rest.split()
    if len(parts) not in (1, 2):
        raise _LineError("expected a value and an optional timestamp")
    timestamp = None
    if len(parts) == 2:
        try:
            timestamp = int(parts[1])
        except ValueError as exc:
            raise _LineError(f"bad timestamp {parts[1]!r}") from exc
    return Sample(name, labels, _parse_value(parts[0]), timestamp)


def parse_prometheus_text(text: str) -> ParseResult:
    """Parse a whole exposition. Comment (`#`) and blank lines are ignored."""
    samples: list[Sample] = []
    skipped = 0
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            samples.append(parse_sample_line(line))
        except _LineError:
            skipped += 1
    return ParseResult(samples, skipped)


@dataclass(frozen=True)
class MetricsSnapshot:
    """The five counters at one moment. A counter absent from the exposition is
    listed in `missing` and absent from `values`."""

    values: Mapping[str, float]
    missing: tuple[str, ...] = ()
    t_unix_ns: int | None = None
    skipped_lines: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "values": dict(self.values),
            "missing": list(self.missing),
            "t_unix_ns": self.t_unix_ns,
            "skipped_lines": self.skipped_lines,
        }


def snapshot_from_text(
    text: str, *, t_unix_ns: int | None = None, counters: tuple[str, ...] = COUNTERS
) -> MetricsSnapshot:
    """Sum each counter over its label sets. Names must match exactly, so
    `vllm:gpu_prefix_cache_hits_total` and `*_created` samples are not counted."""
    parsed = parse_prometheus_text(text)
    totals: dict[str, float] = {}
    wanted = set(counters)
    for sample in parsed.samples:
        if sample.name in wanted:
            totals[sample.name] = totals.get(sample.name, 0.0) + sample.value
    values = {name: totals[name] for name in counters if name in totals}
    missing = tuple(name for name in counters if name not in totals)
    return MetricsSnapshot(values, missing, t_unix_ns, parsed.skipped_lines)


@dataclass(frozen=True)
class ScrapeResult:
    snapshot: MetricsSnapshot | None
    error: str | None = None


async def scrape(client: httpx.AsyncClient, url: str, *, timeout_s: float = 5.0) -> ScrapeResult:
    """GET `url` and snapshot it. Never raises for network, HTTP or parse problems."""
    t_unix_ns = time_ns()
    try:
        response = await client.get(url, timeout=timeout_s)
        response.raise_for_status()
        snapshot = snapshot_from_text(response.text, t_unix_ns=t_unix_ns)
    except (httpx.HTTPError, OSError, ValueError) as exc:
        return ScrapeResult(None, f"scrape {url} failed: {type(exc).__name__}: {exc}")
    return ScrapeResult(snapshot)


class VllmMetricsScraper:
    """Owns an httpx client for repeated scrapes of one /metrics URL."""

    def __init__(
        self, url: str, *, timeout_s: float = 5.0, client: httpx.AsyncClient | None = None
    ) -> None:
        self.url = url
        self.timeout_s = timeout_s
        self._client = client or httpx.AsyncClient()
        self._owns_client = client is None

    async def scrape(self) -> ScrapeResult:
        return await scrape(self._client, self.url, timeout_s=self.timeout_s)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> VllmMetricsScraper:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


@dataclass(frozen=True)
class EpisodeMetrics:
    """One `vllm_metrics.jsonl` line, minus the episode key."""

    before: MetricsSnapshot | None
    after: MetricsSnapshot | None
    delta: Mapping[str, float] | None
    valid_for_episode: bool
    errors: tuple[str, ...] = field(default=())

    @property
    def error(self) -> str | None:
        return "; ".join(self.errors) if self.errors else None

    def to_json(self, episode_key: str) -> dict[str, Any]:
        return {
            "episode_key": episode_key,
            "before": None if self.before is None else self.before.to_json(),
            "after": None if self.after is None else self.after.to_json(),
            "delta": None if self.delta is None else dict(self.delta),
            "valid_for_episode": self.valid_for_episode,
            "error": self.error,
        }


def episode_metrics(
    before: ScrapeResult | MetricsSnapshot | None,
    after: ScrapeResult | MetricsSnapshot | None,
    *,
    concurrency: int,
) -> EpisodeMetrics:
    """Per-episode deltas (after - before) of the five counters."""
    errors: list[str] = []

    def unwrap(item: ScrapeResult | MetricsSnapshot | None, which: str) -> MetricsSnapshot | None:
        if isinstance(item, ScrapeResult):
            if item.error is not None:
                errors.append(f"{which}: {item.error}")
            return item.snapshot
        if item is None:
            errors.append(f"{which}: no scrape")
        return item

    first, second = unwrap(before, "before"), unwrap(after, "after")
    delta: dict[str, float] | None = None
    if first is not None and second is not None:
        missing = sorted(set(first.missing) | set(second.missing))
        if missing:
            errors.append(f"missing counters: {', '.join(missing)}")
        else:
            changes = {name: second.values[name] - first.values[name] for name in COUNTERS}
            # A negative change means the server restarted (counters reset); a
            # non-finite one means a broken counter. Either way the delta means nothing.
            bad = [n for n, c in changes.items() if not math.isfinite(c) or c < 0]
            for name in bad:
                errors.append(f"{name} went from {first.values[name]} to {second.values[name]}")
            delta = None if bad else changes
    return EpisodeMetrics(
        before=first,
        after=second,
        delta=delta,
        valid_for_episode=concurrency == 1 and delta is not None,
        errors=tuple(errors),
    )
