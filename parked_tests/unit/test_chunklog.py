"""chunks.jsonl writer: line format, round trip, append across reopen."""

import json

from openai.types.chat import ChatCompletionChunk

from specrt.llm.chunklog import ChunkLog, ChunkRecord


def chunk(delta, finish=None):
    return ChatCompletionChunk.model_validate(
        {
            "id": "fixture",
            "model": "fixture",
            "created": 1,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
    )


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_lines_round_trip_to_the_original_chunks(tmp_path):
    path = tmp_path / "chunks.jsonl"
    first = [
        ChunkRecord(10, chunk({"role": "assistant"})),
        ChunkRecord(
            25,
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "a",
                            "function": {"name": "get_order", "arguments": '{"id":"42"}'},
                        }
                    ]
                },
                "tool_calls",
            ),
        ),
    ]
    second = [ChunkRecord(90, chunk({"content": "done"}, "stop"))]
    with ChunkLog(path) as log:
        log.write_turn("ep1", 0, first)
        log.write_turn("ep1", 1, second)

    lines = read_lines(path)
    assert [(line["turn_index"], line["chunk_index"], line["t_ns"]) for line in lines] == [
        (0, 0, 10),
        (0, 1, 25),
        (1, 0, 90),
    ]
    assert {line["episode_key"] for line in lines} == {"ep1"}
    rebuilt = [ChatCompletionChunk.model_validate(line["raw"]) for line in lines]
    assert rebuilt == [record.raw for record in first + second]
    # Same serialization as the conformance probe: unset fields stay absent.
    assert "content" not in lines[0]["raw"]["choices"][0]["delta"]


def test_reopening_appends_instead_of_truncating(tmp_path):
    path = tmp_path / "chunks.jsonl"
    record = ChunkRecord(1, chunk({"content": "x"}, "stop"))
    with ChunkLog(path) as log:
        log.write_turn("ep1", 0, [record])
    with ChunkLog(path) as log:
        log.write_turn("ep2", 0, [record])
    assert [line["episode_key"] for line in read_lines(path)] == ["ep1", "ep2"]
    assert b"\r\n" not in path.read_bytes()
