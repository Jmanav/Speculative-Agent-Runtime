"""Telemetry: OTel spans, JSONL export, vLLM metrics.

Entry points (see `tracing.py` for the episode lifecycle):
- `Telemetry`, `EpisodeInfo`, `EpisodeTrace`: per-run provider and per-episode traces.
- `JsonlSpanExporter`, `EpisodeIndex`: the spans.jsonl writer.
- `VllmMetricsScraper`, `episode_metrics`: per-episode vLLM counter deltas.
"""

from specrt.telemetry.jsonl_exporter import EpisodeClock, EpisodeIndex, JsonlSpanExporter
from specrt.telemetry.tracing import EpisodeInfo, EpisodeTrace, PendingSpan, Telemetry
from specrt.telemetry.vllm_metrics import (
    EpisodeMetrics,
    MetricsSnapshot,
    ScrapeResult,
    VllmMetricsScraper,
    episode_metrics,
)

__all__ = [
    "EpisodeClock",
    "EpisodeIndex",
    "EpisodeInfo",
    "EpisodeMetrics",
    "EpisodeTrace",
    "JsonlSpanExporter",
    "MetricsSnapshot",
    "PendingSpan",
    "ScrapeResult",
    "Telemetry",
    "VllmMetricsScraper",
    "episode_metrics",
]
