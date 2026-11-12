# 0002: JSONL span files are the telemetry source of truth

- **Status:** accepted
- **Date:** 2026-11-12
- **Phase:** 1

## Context

Benchmark jobs run on preemptible environments (Kaggle, Modal, RunPod, a shared H100) that may have no collector, no network, and can die mid-run. Published figures (README, arXiv report) must regenerate from files.

## Decision

Analysis reads only JSONL span files. Telemetry uses dual export: a custom JSONL `SpanExporter` (`src/specrt/telemetry/jsonl_exporter.py`) is always on; OTLP export to a collector is optional. Jaeger and Grafana are for interactive viewing only.

## Alternatives

- **Query Jaeger or Tempo for analysis:** rejected. It ties results to a running service and loses data when the job dies.

## Consequences

- Results are versionable, archivable and reproducible without any service.
- The JSONL exporter must be robust to abrupt termination (append-only, flushed per span).
- Interactive viewers can drift from the files; the files win.
