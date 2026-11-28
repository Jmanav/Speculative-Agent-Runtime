"""Timestamped stream chunks and the append-only chunks.jsonl writer.

Each line of chunks.jsonl is one received SDK chunk:

    {"episode_key": str, "turn_index": int, "chunk_index": int, "t_ns": int, "raw": {...}}

`raw` uses the same serialization as the conformance probe
(`model_dump(mode="json", exclude_unset=True)`), so analysis reads one format and
`ChatCompletionChunk.model_validate(line["raw"])` rebuilds the original chunk.

Lines are written after a turn's stream closes, never inside the receive loop, so
the baseline hot path stays free of file I/O. Callers should also write the
partial chunks carried by a StreamFailure. Lines from episodes with no summary
line in episodes.jsonl are ignored by analysis, so no fsync is done here.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

from openai.types.chat import ChatCompletionChunk


@dataclass(frozen=True)
class ChunkRecord:
    """One received SDK chunk, with time relative to the episode origin."""

    t_ns: int
    raw: ChatCompletionChunk


class ChunkLog:
    """Appends chunk records to a chunks.jsonl file."""

    def __init__(self, path: Path) -> None:
        self._file = path.open("a", encoding="utf-8", newline="\n")

    def write_turn(self, episode_key: str, turn_index: int, records: Sequence[ChunkRecord]) -> None:
        for chunk_index, record in enumerate(records):
            line = {
                "episode_key": episode_key,
                "turn_index": turn_index,
                "chunk_index": chunk_index,
                "t_ns": record.t_ns,
                "raw": record.raw.model_dump(mode="json", exclude_unset=True),
            }
            self._file.write(json.dumps(line, separators=(",", ":")) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
