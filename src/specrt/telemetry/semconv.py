"""Attribute-name constants (pinned gen_ai.* plus specrt.*).

phases.md step 1.6, decision 5. The OTel GenAI semantic conventions have Development
status and still rename attributes between releases, so this module is the one internal
mapping from "what we mean" to "the key we write". Analysis code imports these
constants instead of repeating strings.

The `gen_ai.*` values are written as literals, not imported from the package's private
`_incubating` module, so the on-disk schema cannot change silently when the package is
upgraded. `tests/unit/test_telemetry.py` checks every literal against the installed
`opentelemetry-semantic-conventions` (pinned: 0.66b2, see docs/versions.md). A version
bump that renames one fails that test, and the rename then needs an ADR (ADR 0006).
In 0.66b2 every `gen_ai.*` constant is still present with the value used here, but is
annotated "Deprecated: Moved to the OpenTelemetry GenAI semantic conventions repository"
(the names moved to a separate repo; the names themselves are unchanged).

Everything the GenAI conventions do not cover lives under `specrt.*`.
"""

from __future__ import annotations

from typing import Final

SEMCONV_PACKAGE_VERSION: Final = "0.66b2"

# --- Resource -------------------------------------------------------------------------
SERVICE_NAME: Final = "service.name"
SERVICE_NAME_VALUE: Final = "specrt"
RUN_ID: Final = "specrt.run_id"

# --- gen_ai.* (verified against opentelemetry-semantic-conventions 0.66b2) -------------
GEN_AI_OPERATION_NAME: Final = "gen_ai.operation.name"
GEN_AI_REQUEST_MODEL: Final = "gen_ai.request.model"
GEN_AI_REQUEST_TEMPERATURE: Final = "gen_ai.request.temperature"
GEN_AI_USAGE_INPUT_TOKENS: Final = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS: Final = "gen_ai.usage.output_tokens"
GEN_AI_RESPONSE_FINISH_REASONS: Final = "gen_ai.response.finish_reasons"
GEN_AI_TOOL_NAME: Final = "gen_ai.tool.name"
GEN_AI_TOOL_CALL_ID: Final = "gen_ai.tool.call.id"
GEN_AI_TOOL_TYPE: Final = "gen_ai.tool.type"

# Enum values for the attributes above.
GEN_AI_OPERATION_CHAT: Final = "chat"  # GenAiOperationNameValues.CHAT
GEN_AI_TOOL_TYPE_FUNCTION: Final = "function"

# --- agent.episode (root) -------------------------------------------------------------
EPISODE_KEY: Final = "specrt.episode_key"
ARM: Final = "specrt.arm"
WORKLOAD: Final = "specrt.workload"
TASK_ID: Final = "specrt.task_id"
REPEAT: Final = "specrt.repeat"
SEED: Final = "specrt.seed"
GIT_SHA: Final = "specrt.git_sha"
TOOL_CALL_PARSER: Final = "specrt.tool_call_parser"
LATENCY_PROFILE: Final = "specrt.latency_profile"
LATENCY_SCALE: Final = "specrt.latency_scale"
CONCURRENCY_LEVEL: Final = "specrt.concurrency_level"
WARMUP: Final = "specrt.warmup"  # step 1.8: warmup episodes are excluded from analysis
# Set when the episode ends.
SUCCESS: Final = "specrt.success"
N_TURNS: Final = "specrt.n_turns"
N_TOOL_CALLS: Final = "specrt.n_tool_calls"  # also on agent.turn (per turn)
E2E_S: Final = "specrt.e2e_s"

# --- agent.turn -----------------------------------------------------------------------
TURN_INDEX: Final = "specrt.turn_index"
IS_FINAL: Final = "specrt.is_final"

# --- agent.context_build --------------------------------------------------------------
N_MESSAGES: Final = "specrt.n_messages"
# Characters of the compact JSON serialization of the `messages` list (tools excluded).
PROMPT_CHARS: Final = "specrt.prompt_chars"
# sha256 hex of the serialized stable prefix: the system message plus the tools payload.
PREFIX_HASH: Final = "specrt.prefix_hash"

# --- chat {model} ---------------------------------------------------------------------
LLM_CACHED_TOKENS: Final = "specrt.llm.cached_tokens"  # only when the server reports it
LLM_TTFT_S: Final = "specrt.llm.ttft_s"
LLM_DECODE_S: Final = "specrt.llm.decode_s"
LLM_TPOT_S: Final = "specrt.llm.tpot_s"  # decode_s / (output_tokens - 1); omitted if undefined
LLM_N_CHUNKS: Final = "specrt.llm.n_chunks"

# Span events on chat {model}. Only FIRST_TOKEN is emitted online; the other two are
# derived offline from chunks.jsonl (step 1.7). Names are reserved here.
EVENT_FIRST_TOKEN: Final = "specrt.first_token"
EVENT_TOOL_CALL_NAME_SEEN: Final = "specrt.tool_call.name_seen"
EVENT_TOOL_CALL_ARGS_CLOSED: Final = "specrt.tool_call.args_closed"
EVENT_ATTR_INDEX: Final = "index"
EVENT_ATTR_NAME: Final = "name"

# --- execute_tool {tool} --------------------------------------------------------------
TOOL_CALL_INDEX: Final = "specrt.tool.call_index"  # the model's tool_calls index in the turn
TOOL_READ_ONLY: Final = "specrt.tool.read_only"
TOOL_SIDE_EFFECTING: Final = "specrt.tool.side_effecting"
TOOL_INJECTED_LATENCY_S: Final = "specrt.tool.injected_latency_s"
TOOL_OUTCOME: Final = "specrt.tool.outcome"  # ok / error / timeout / cancelled
TOOL_DISPATCH: Final = "specrt.tool.dispatch"  # post_stream / eager / speculative
TOOL_SPECULATIVE: Final = "specrt.tool.speculative"
TOOL_ARGS_BYTES: Final = "specrt.tool.args_bytes"

# --- agent.append ---------------------------------------------------------------------
N_RESULTS: Final = "specrt.n_results"

# --- Reserved for later phases (defined now so the schema is stable) ------------------
SPEC_PREDICTOR: Final = "specrt.spec.predictor"
SPEC_P: Final = "specrt.spec.p"
SPEC_OUTCOME: Final = "specrt.spec.outcome"  # hit_inflight / hit_done / miss / cancelled / stale
SPEC_WASTED_S: Final = "specrt.spec.wasted_s"
SESSION_ID: Final = "specrt.session_id"  # Phase 3

# --- Span names -----------------------------------------------------------------------
SPAN_EPISODE: Final = "agent.episode"
SPAN_TURN: Final = "agent.turn"
SPAN_CONTEXT_BUILD: Final = "agent.context_build"
SPAN_LLM_TTFT: Final = "llm.ttft"
SPAN_LLM_DECODE: Final = "llm.decode"
SPAN_APPEND: Final = "agent.append"
SPAN_PREDICT: Final = "predict"  # reserved (Phase 4)


def chat_span_name(model: str) -> str:
    """`chat {model}`, the GenAI convention's `{gen_ai.operation.name} {gen_ai.request.model}`."""
    return f"{GEN_AI_OPERATION_CHAT} {model}"


def execute_tool_span_name(tool: str) -> str:
    """`execute_tool {tool}`, the GenAI convention's tool-execution span name."""
    return f"execute_tool {tool}"


def speculate_span_name(tool: str) -> str:
    """`speculate {tool}`, reserved for Phase 4."""
    return f"speculate {tool}"
