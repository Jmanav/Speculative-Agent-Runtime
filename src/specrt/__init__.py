"""Speculative Agent Runtime: a drop-in, safety-gated latency runtime for open-weights agents.

Top-level exports so you can do:
    from specrt import SpecrtSettings, EpisodeRecord, ToolCall, ...
"""

__version__ = "0.0.0"

# Re-export the main types so they're accessible from the top-level package
from specrt.config import SpecrtSettings
from specrt.types import (
    EpisodeRecord,
    ToolCall,
    ToolDispatch,
    ToolOutcome,
    ToolResult,
    TurnRecord,
)

__all__ = [
    "SpecrtSettings",
    "EpisodeRecord",
    "ToolCall",
    "ToolDispatch",
    "ToolOutcome",
    "ToolResult",
    "TurnRecord",
]
