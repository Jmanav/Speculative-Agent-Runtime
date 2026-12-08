"""vLLM /metrics parsing, per-episode deltas and scrape error capture (no network).

The fixtures are trimmed copies (first 135 lines, which include the five counters)
of the /metrics expositions captured before and after the step 1.2 Kaggle run
1795840182088998306 against vLLM 0.10.2.
"""

import asyncio
import math
from pathlib import Path

import httpx
import pytest

from specrt.telemetry.vllm_metrics import (
    COUNTERS,
    GENERATION_TOKENS,
    NUM_PREEMPTIONS,
    PREFIX_CACHE_HITS,
    PREFIX_CACHE_QUERIES,
    PROMPT_TOKENS,
    MetricsSnapshot,
    ScrapeResult,
    VllmMetricsScraper,
    episode_metrics,
    parse_prometheus_text,
    parse_sample_line,
    snapshot_from_text,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
BEFORE = (FIXTURES / "vllm_0.10.2_metrics_before.txt").read_text(encoding="utf-8")
AFTER = (FIXTURES / "vllm_0.10.2_metrics_after.txt").read_text(encoding="utf-8")


def test_real_vllm_exposition_reproduces_the_kaggle_run_deltas():
    before, after = snapshot_from_text(BEFORE), snapshot_from_text(AFTER)
    assert before.missing == () and after.missing == ()
    assert before.skipped_lines == 0 and after.skipped_lines == 0
    metrics = episode_metrics(before, after, concurrency=1)
    assert metrics.delta == {
        PROMPT_TOKENS: 1814,
        GENERATION_TOKENS: 216,
        PREFIX_CACHE_QUERIES: 1814,
        PREFIX_CACHE_HITS: 1344,
        NUM_PREEMPTIONS: 0,
    }
    assert metrics.delta[PREFIX_CACHE_HITS] <= metrics.delta[PREFIX_CACHE_QUERIES]
    assert metrics.valid_for_episode is True
    assert metrics.error is None


def test_parsing_real_exposition_keeps_labels_and_infinite_buckets():
    parsed = parse_prometheus_text(AFTER)
    assert parsed.skipped_lines == 0
    (prompt,) = [s for s in parsed.samples if s.name == PROMPT_TOKENS]
    assert prompt.labels == {"engine": "0", "model_name": "Qwen/Qwen3-4B-Instruct-2507"}
    assert prompt.value == 1814.0
    inf_buckets = [s for s in parsed.samples if s.labels.get("le") == "+Inf"]
    assert inf_buckets  # histogram +Inf buckets parse as label values
    assert not any(s.name.startswith("#") for s in parsed.samples)


def test_sample_line_edge_cases():
    s = parse_sample_line('m{a="x,y",b="q\\"uo\\\\te\\n",c=""} +Inf 1712345678000')
    assert s.labels == {"a": "x,y", "b": 'q"uo\\te\n', "c": ""}
    assert s.value == math.inf and s.timestamp_ms == 1712345678000
    assert math.isnan(parse_sample_line("m NaN").value)
    assert parse_sample_line("m -Inf").value == -math.inf
    assert parse_sample_line("m 7.358021632e+09").value == 7.358021632e09
    assert parse_sample_line('m{a="1",} 2').labels == {"a": "1"}  # trailing comma
    assert parse_sample_line("  m{}   3  ").value == 3.0


def test_malformed_lines_are_skipped_and_counted():
    text = "\n".join(
        [
            "# HELP vllm:prompt_tokens_total x",
            "# TYPE vllm:prompt_tokens_total counter",
            "",
            'vllm:prompt_tokens_total{engine="0"} 5',
            'broken{a="unterminated} 1',
            "novalue",
            "m 1 notatimestamp",
            "m abc",
            "# EOF",
        ]
    )
    parsed = parse_prometheus_text(text)
    assert [s.name for s in parsed.samples] == ["vllm:prompt_tokens_total"]
    assert parsed.skipped_lines == 4


def test_snapshot_sums_label_sets_and_ignores_gpu_duplicates():
    text = "\n".join(
        [
            'vllm:prefix_cache_hits_total{engine="0"} 10',
            'vllm:prefix_cache_hits_total{engine="1"} 5',
            'vllm:gpu_prefix_cache_hits_total{engine="0"} 999',
            'vllm:prefix_cache_hits_created{engine="0"} 1.7e9',
        ]
    )
    snap = snapshot_from_text(text)
    assert snap.values == {PREFIX_CACHE_HITS: 15.0}
    assert set(snap.missing) == set(COUNTERS) - {PREFIX_CACHE_HITS}


def full(values):
    return MetricsSnapshot({name: float(values.get(name, 0)) for name in COUNTERS})


def test_concurrency_above_one_is_not_valid_for_the_episode():
    metrics = episode_metrics(full({}), full({PROMPT_TOKENS: 3}), concurrency=4)
    assert metrics.delta is not None and metrics.delta[PROMPT_TOKENS] == 3
    assert metrics.valid_for_episode is False
    assert metrics.error is None


def test_counter_reset_and_missing_counters_void_the_delta():
    reset = episode_metrics(full({PROMPT_TOKENS: 100}), full({PROMPT_TOKENS: 4}), concurrency=1)
    assert reset.delta is None and reset.valid_for_episode is False
    assert PROMPT_TOKENS in (reset.error or "")

    partial = MetricsSnapshot({PROMPT_TOKENS: 1.0}, missing=COUNTERS[1:])
    missing = episode_metrics(partial, full({}), concurrency=1)
    assert missing.delta is None and missing.valid_for_episode is False
    assert "missing counters" in (missing.error or "")


def test_scrape_errors_are_recorded_not_raised():
    failed = ScrapeResult(None, "scrape failed: ConnectError")
    metrics = episode_metrics(failed, full({}), concurrency=1)
    assert metrics.delta is None and metrics.valid_for_episode is False
    assert metrics.error == "before: scrape failed: ConnectError"
    line = metrics.to_json("ep-1")
    assert set(line) == {"episode_key", "before", "after", "delta", "valid_for_episode", "error"}
    assert line["before"] is None and line["after"]["values"][PROMPT_TOKENS] == 0.0

    assert episode_metrics(None, None, concurrency=1).error == "before: no scrape; after: no scrape"


def run_scrape(handler):
    async def go():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async with VllmMetricsScraper("http://vllm/metrics", client=client) as scraper:
            result = await scraper.scrape()
        await client.aclose()
        return result

    return asyncio.run(go())


def test_scrape_success_and_json_line():
    before = run_scrape(lambda request: httpx.Response(200, text=BEFORE))
    after = run_scrape(lambda request: httpx.Response(200, text=AFTER))
    assert before.error is None and before.snapshot is not None
    assert before.snapshot.t_unix_ns is not None
    line = episode_metrics(before, after, concurrency=1).to_json("ep-1")
    assert line["delta"][PREFIX_CACHE_HITS] == 1344
    assert line["valid_for_episode"] is True and line["error"] is None


@pytest.mark.parametrize(
    "handler",
    [
        lambda request: httpx.Response(500, text="oops"),
        lambda request: (_ for _ in ()).throw(httpx.ConnectError("refused", request=request)),
        lambda request: (_ for _ in ()).throw(httpx.ReadTimeout("slow", request=request)),
    ],
    ids=["http-500", "connect-error", "timeout"],
)
def test_scrape_failures_become_errors(handler):
    result = run_scrape(handler)
    assert result.snapshot is None
    assert result.error is not None and "http://vllm/metrics" in result.error


def test_scraper_owns_and_closes_its_default_client():
    async def go():
        scraper = VllmMetricsScraper("http://127.0.0.1:9/metrics", timeout_s=0.01)
        await scraper.aclose()
        return scraper._client.is_closed

    assert asyncio.run(go()) is True
