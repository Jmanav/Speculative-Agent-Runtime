"""Conformance probe: send fixed prompts that force tool calls, save raw chunks.

This script tests how a (model, parser) pair streams tool calls.
It answers the key question: do arguments arrive incrementally, atomically
per call, or only at the end of the message?

Run on Kaggle/H100 after starting vLLM, or import and call from deploy/kaggle/.

Usage:
    python -m tests.conformance.probe_stream \
        --base-url http://localhost:8000/v1 \
        --model Qwen/Qwen3-4B-Instruct-2507 \
        --parser hermes \
        --output-dir bench/results/conformance

phases.md step 1.2.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

# ---------------------------------------------------------------------------
# Probe prompts: each is designed to force a specific number of tool calls
# ---------------------------------------------------------------------------

# Fake tool schemas we send to the model — simple enough to work with any model
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_customer",
            "description": "Look up a customer by email address.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email": {"type": "string", "description": "Customer email"},
                },
                "required": ["email"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Get details of an order by ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "The order ID"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_kb",
            "description": "Search the knowledge base for an article.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                },
                "required": ["query"],
            },
        },
    },
]

# System prompt that encourages the model to use tools
SYSTEM_PROMPT = (
    "You are a customer-support agent. Use the provided tools to help the customer. "
    "Always use tools to look up information; never guess. "
    "If you need multiple pieces of information, request all the tools you need at once. "
    "After the tool calls, include a short text acknowledgment only when requested."
)

# Expected calls are compared as a multiset, so order within one turn is free.
ORDER_CALLS = [("get_order", {"order_id": f"ORD-{n:03d}"}) for n in range(1, 4)]
CUSTOMER_CALL = ("get_customer", {"email": "alice@example.com"})
PROBES = [
    ("single_call", "Look up customer alice@example.com.", [CUSTOMER_CALL]),
    ("two_calls", "Look up orders ORD-001 and ORD-002.", ORDER_CALLS[:2]),
    ("three_calls", "Look up orders ORD-001, ORD-002, and ORD-003.", ORDER_CALLS),
    (
        "call_then_text",
        "Look up customer alice@example.com. In this same response, after the tool call, "
        "write the acknowledgment: Lookup requested.",
        [CUSTOMER_CALL],
    ),
    (
        "mixed_tools",
        "Look up customer bob@example.com and search the knowledge base for 'refund policy'.",
        [("get_customer", {"email": "bob@example.com"}), ("search_kb", {"query": "refund policy"})],
    ),
]


# Data types for recording chunks
# ---------------------------------------------------------------------------


@dataclass
class ChunkRecord:
    """One raw chunk from the streaming response."""

    # Nanoseconds since the probe started (monotonic clock)
    t_ns: int
    # Index of this chunk in the stream (0, 1, 2, ...)
    chunk_index: int
    # The raw delta content (text fragment or None)
    content: str | None = None
    # Tool call fragments from this chunk (if any)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    # Finish reason (None until the last chunk: "stop" or "tool_calls")
    finish_reason: str | None = None
    # Usage info from the final chunk (if include_usage was set)
    usage: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProbeResult:
    """Result of one probe (one prompt sent to the model)."""

    # Probe name (e.g. "single_call")
    name: str
    # Model and parser used
    model: str
    parser: str
    # The messages sent to the model
    messages: list[dict[str, Any]] = field(default_factory=list)
    # Every raw chunk received, with timestamps
    chunks: list[ChunkRecord] = field(default_factory=list)
    # Assembled tool calls from the response
    tool_calls_assembled: list[dict[str, Any]] = field(default_factory=list)
    # Any text content in the response (for call_then_text probe)
    text_content: str = ""
    # Error message if the probe failed
    error: str | None = None

    # --- Derived (filled by analyze_result) ---
    # How many tool calls were found
    n_tool_calls: int = 0
    # How arguments arrived: "incremental", "atomic_per_call", "end_of_message", "broken"
    args_mode: str = ""
    stream_end_ns: int | None = None
    task_success: bool = False
    failures: list[str] = field(default_factory=list)
    # Per-call detail: at which chunk index did the name appear? args close?
    per_call_detail: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Core probe logic
# ---------------------------------------------------------------------------


async def run_one_probe(
    client: AsyncOpenAI,
    model: str,
    parser: str,
    probe_name: str,
    user_message: str,
    origin_ns: int,
) -> ProbeResult:
    """Send one probe prompt and record every chunk with timestamps.

    Args:
        client: the OpenAI-compatible async client (pointed at vLLM)
        model: model name to request
        parser: parser name (for recording, not sent to API)
        probe_name: human-readable name of this probe
        user_message: the user's message to send
        origin_ns: monotonic clock origin for relative timestamps
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    result = ProbeResult(name=probe_name, model=model, parser=parser, messages=messages)

    try:
        # stream=True: get the response token by token
        # stream_options={"include_usage": True}: get token counts in the final chunk
        stream = await client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            temperature=0,  # greedy decoding for reproducibility
            seed=42,
            stream=True,
            stream_options={"include_usage": True},
        )

        chunk_index = 0
        async for chunk in stream:
            t_ns = time.perf_counter_ns() - origin_ns  # relative timestamp
            choice = chunk.choices[0] if chunk.choices else None

            record = ChunkRecord(
                t_ns=t_ns,
                chunk_index=chunk_index,
                raw=chunk.model_dump(mode="json", exclude_unset=True),
            )

            if choice:
                delta = choice.delta
                record.finish_reason = choice.finish_reason

                # Text content fragment
                if delta.content:
                    record.content = delta.content

                # Tool call fragments
                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        tc_dict: dict[str, Any] = {}
                        idx = tc.index
                        tc_dict["index"] = idx

                        if tc.id:
                            tc_dict["id"] = tc.id
                        if tc.function:
                            if tc.function.name:
                                tc_dict["name"] = tc.function.name
                            if tc.function.arguments:
                                tc_dict["arguments"] = tc.function.arguments

                        record.tool_calls.append(tc_dict)

            # Usage info in the final chunk
            if chunk.usage:
                record.usage = {
                    "prompt_tokens": chunk.usage.prompt_tokens,
                    "completion_tokens": chunk.usage.completion_tokens,
                    "total_tokens": chunk.usage.total_tokens,
                }
                # Check for cached tokens (may not exist)
                ptd = getattr(chunk.usage, "prompt_tokens_details", None)
                if ptd and hasattr(ptd, "cached_tokens"):
                    record.usage["cached_tokens"] = ptd.cached_tokens

            result.chunks.append(record)
            chunk_index += 1

        result.stream_end_ns = time.perf_counter_ns() - origin_ns

    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"

    return result


def analyze_result(result: ProbeResult) -> None:
    """Score the completed observation offline. All timing is client receive time."""
    expected = next(calls for name, _, calls in PROBES if name == result.name)
    schemas = {s["function"]["name"]: s["function"]["parameters"] for s in TOOL_SCHEMAS}
    by_index: dict[int, list[tuple[ChunkRecord, dict[str, Any]]]] = {}
    last_payload = None
    finish = None
    for chunk in result.chunks:
        if chunk.content or chunk.tool_calls:
            last_payload = chunk
        if chunk.finish_reason:
            finish = chunk.finish_reason
        for delta in chunk.tool_calls:
            by_index.setdefault(delta["index"], []).append((chunk, delta))

    result.text_content = "".join(c.content or "" for c in result.chunks)
    result.n_tool_calls = len(by_index)
    result.failures = []
    result.per_call_detail = []
    result.tool_calls_assembled = []
    complete = (
        not result.error and result.stream_end_ns is not None and finish in {"stop", "tool_calls"}
    )
    if not complete:
        result.failures.append(result.error or f"Incomplete response (finish_reason={finish!r})")

    actual = []
    ids: set[str] = set()
    for index, fragments in sorted(by_index.items()):
        name = "".join(d.get("name", "") for _, d in fragments)
        call_id = "".join(d.get("id", "") for _, d in fragments)
        arguments = ""
        args_closed = None
        arg_chunks = set()
        name_seen = None
        name_end = None
        id_end = None
        for chunk, delta in fragments:
            if delta.get("name"):
                if name_seen is None:
                    name_seen = chunk.chunk_index
                name_end = chunk
            if delta.get("id"):
                id_end = chunk
            fragment = delta.get("arguments")
            if fragment:
                arg_chunks.add(chunk.chunk_index)
                arguments += fragment
                try:
                    obj = json.loads(arguments)
                except ValueError:
                    args_closed = None
                else:
                    if isinstance(obj, dict) and args_closed is None:
                        args_closed = chunk

        params = json.loads(arguments) if args_closed is not None else None
        schema = schemas.get(name)
        valid = (
            schema is not None
            and isinstance(params, dict)
            and all(isinstance(params.get(k), str) for k in schema["required"])
            and name_end is not None
            and id_end is not None
            and call_id not in ids
        )
        ids.add(call_id)
        ready = None
        mode = "broken"
        if valid and complete:
            ready = max((args_closed, name_end, id_end), key=lambda c: c.chunk_index)
            if len(arg_chunks) > 1:
                mode = "incremental"
            elif args_closed.chunk_index == last_payload.chunk_index:
                mode = "end_of_message"
            else:
                mode = "atomic_per_call"
        actual.append((name, json.dumps(params, sort_keys=True)))
        result.tool_calls_assembled.append(
            {"index": index, "id": call_id, "name": name, "arguments": arguments}
        )
        result.per_call_detail.append(
            {
                "index": index,
                "classification": mode,
                "name_chunk": name_seen,
                "args_chunks": sorted(arg_chunks),
                "first_args_chunk": min(arg_chunks, default=None),
                "last_args_chunk": max(arg_chunks, default=None),
                "n_args_chunks": len(arg_chunks),
                "args_closed_chunk": args_closed.chunk_index if args_closed else None,
                "args_closed_ns": args_closed.t_ns if args_closed else None,
                "ready_chunk": ready.chunk_index if ready else None,
                "ready_ns": ready.t_ns if ready else None,
                "window_to_stream_end_ns": result.stream_end_ns - ready.t_ns if ready else None,
                "window_to_last_payload_ns": last_payload.t_ns - ready.t_ns if ready else None,
            }
        )

    modes = {d["classification"] for d in result.per_call_detail}
    if not modes or "broken" in modes or not complete:
        result.args_mode = "broken"
        result.failures.append("Missing, invalid or incomplete tool call")
    elif "incremental" in modes:
        result.args_mode = "incremental"
    elif "atomic_per_call" in modes:
        result.args_mode = "atomic_per_call"
    else:
        result.args_mode = "end_of_message"

    wanted = Counter((name, json.dumps(args, sort_keys=True)) for name, args in expected)
    if Counter(actual) != wanted:
        result.failures.append(f"Expected {list(wanted.elements())}, received {actual}")
    if result.name == "call_then_text":
        last_ready = max(
            (d["ready_chunk"] for d in result.per_call_detail if d["ready_chunk"] is not None),
            default=None,
        )
        trailing = "".join(
            c.content or ""
            for c in result.chunks
            if last_ready is not None and c.chunk_index > last_ready
        )
        if "lookup requested" not in trailing.casefold():
            result.failures.append("Missing requested acknowledgment after the call")
    result.task_success = not result.failures


# Run all probes and save results
# ---------------------------------------------------------------------------


def _save_results(results: list[ProbeResult], model: str, parser: str, output_dir: Path) -> None:
    """Save probe results to a JSONL file (sync I/O, called outside the event loop)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"probe_{model.replace('/', '_')}_{parser}_{time.time_ns()}.jsonl"

    with open(output_file, "x", encoding="utf-8") as f:
        for r in results:
            d = asdict(r)
            f.write(json.dumps(d, default=str) + "\n")

    print(f"\nResults saved to: {output_file}")


def _print_summary(results: list[ProbeResult], model: str, parser: str) -> None:
    """Print a summary table of all probe results."""
    print("\n" + "=" * 70)
    print(f"CONFORMANCE SUMMARY: {model} + {parser}")
    print("=" * 70)
    print(f"{'Probe':<20} {'Calls':>5} {'Mode':<20} {'Chunks':>6}")
    print("-" * 70)
    for r in results:
        print(f"{r.name:<20} {r.n_tool_calls:>5} {r.args_mode:<20} {len(r.chunks):>6}")
    print("-" * 70)

    print(f"Correct responses: {sum(r.task_success for r in results)}/{len(results)}")
    for result in results:
        print(result.name, result.failures or "PASS")
        for call in result.per_call_detail:
            print(
                "  call",
                call["index"],
                call["classification"],
                "ready to stream end (ns):",
                call["window_to_stream_end_ns"],
            )


async def run_all_probes(
    base_url: str,
    model: str,
    parser: str,
    output_dir: Path,
) -> list[ProbeResult]:
    """Run all conformance probes and save results to output_dir."""

    # AsyncOpenAI client pointed at vLLM
    client = AsyncOpenAI(
        base_url=base_url,
        api_key="not-needed",  # vLLM doesn't need an API key
    )

    results: list[ProbeResult] = []
    async with client:
        for probe_name, user_message, _ in PROBES:
            result = await run_one_probe(
                client, model, parser, probe_name, user_message, time.perf_counter_ns()
            )
            analyze_result(result)
            results.append(result)

    # File I/O is sync — fine for a small write at the end of a probe run
    _save_results(results, model, parser, output_dir)
    _print_summary(results, model, parser)

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Conformance probe: test how a vLLM (model, parser) pair streams tool calls."
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
        help="vLLM OpenAI-compatible API base URL",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="Model name to request",
    )
    parser.add_argument(
        "--parser",
        default="hermes",
        help="Tool-call parser name (for recording; not sent to the API)",
    )
    parser.add_argument(
        "--output-dir",
        default="bench/results/conformance",
        help="Directory to save results",
    )

    args = parser.parse_args()

    asyncio.run(
        run_all_probes(
            base_url=args.base_url,
            model=args.model,
            parser=args.parser,
            output_dir=Path(args.output_dir),
        )
    )


if __name__ == "__main__":
    main()
