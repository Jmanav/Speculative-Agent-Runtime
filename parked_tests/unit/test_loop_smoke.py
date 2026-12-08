"""End-to-end smoke harness against an oracle fake model (no GPU, no network)."""

import asyncio
import json

from openai.types.chat import ChatCompletionChunk

from bench import loop_smoke
from specrt.tools.domains.shopdesk import generate_tasks


def chunk(delta=None, finish=None, usage=None):
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return ChatCompletionChunk.model_validate(
        {"id": "x", "model": "m", "created": 1, "object": "chat.completion.chunk",
         "choices": choices, "usage": usage}
    )  # fmt: skip


class Stream:
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return None

    async def __aiter__(self):
        for item in self.chunks:
            yield item


class OracleModel:
    """Plays each task's reference calls, one per turn, then answers with its facts."""

    def __init__(self, tasks):
        self.by_prompt = {t.prompt: t for t in tasks}
        self.chat = type("Chat", (), {"completions": self})()

    async def create(self, **kwargs):
        messages = kwargs["messages"]
        task = self.by_prompt[messages[1]["content"]]
        done = sum(1 for m in messages if m["role"] == "tool")
        usage = {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105,
                 "prompt_tokens_details": {"cached_tokens": 64 if done else 0}}  # fmt: skip
        if done < len(task.reference_calls):
            call = task.reference_calls[done]
            function = {"name": call.name, "arguments": json.dumps(call.arguments)}
            delta = {"index": 0, "id": f"call{done}", "function": function}
            chunks = [chunk({"tool_calls": [delta]}), chunk({}, "tool_calls")]
        else:
            answer = "Here you go: " + "; ".join(group[0] for group in task.required_facts)
            chunks = [chunk({"content": answer}), chunk({}, "stop")]
        return Stream([*chunks, chunk(usage=usage)])

    async def close(self):
        return None


def test_pick_tasks_takes_the_first_of_each_template():
    tasks = generate_tasks(0)
    picked = loop_smoke.pick_tasks(tasks, 2)
    assert len(picked) == 12
    assert [t.task_id for t in picked[:2]] == [tasks[0].task_id, tasks[1].task_id]


def test_smoke_run_writes_episodes_and_chunks(tmp_path, monkeypatch):
    oracle = OracleModel(generate_tasks(0))
    monkeypatch.setattr(loop_smoke, "AsyncOpenAI", lambda **kwargs: oracle)
    summaries = asyncio.run(loop_smoke.run_smoke("http://unused", "m", tmp_path, latency_scale=0.0))

    assert len(summaries) == 6
    assert all(s["success"] for s in summaries), [s["reasons"] for s in summaries]
    assert all(s["stop_reason"] == "final" for s in summaries)
    assert all(s["n_tool_calls"] == s["reference_tool_calls"] for s in summaries)

    lines = (tmp_path / "loop" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["task_id"] for line in lines] == [s["task_id"] for s in summaries]
    first = json.loads(lines[0])
    assert [t["cached_tokens"] for t in first["turns"]][:2] == [0, 64]
    assert first["messages"][0]["role"] == "system"

    chunk_lines = (tmp_path / "loop" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    keys = {json.loads(line)["episode_key"] for line in chunk_lines}
    assert keys == {s["task_id"] for s in summaries}
