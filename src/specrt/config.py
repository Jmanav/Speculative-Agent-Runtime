"""Runtime settings: endpoints, model, tool-call parser, paths.

Uses pydantic-settings, which loads values from environment variables and .env files.
This means you can configure specrt by setting env vars:
    export SPECRT_VLLM_BASE_URL=http://localhost:8000/v1
    export SPECRT_MODEL=Qwen/Qwen3-4B

Or by creating a .env file with the same keys.

Why pydantic-settings?
- One source of truth for all config (no scattered os.getenv calls)
- Validation: wrong types are caught at startup, not at runtime
- Defaults: sensible defaults so you only override what you need

phases.md step 1.1.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SpecrtSettings(BaseSettings):
    """All runtime settings for specrt.

    Values are loaded in this priority order (highest wins):
    1. Constructor arguments (in code)
    2. Environment variables (prefixed with SPECRT_)
    3. .env file
    4. Defaults defined here
    """

    # --- Settings config ---
    # model_config is a pydantic-settings thing: it tells pydantic-settings
    # to look for env vars with the SPECRT_ prefix and to read .env files.
    model_config = SettingsConfigDict(
        env_prefix="SPECRT_",  # SPECRT_MODEL -> settings.model
        env_file=".env",  # also read from .env file
        env_file_encoding="utf-8",
        extra="ignore",  # don't error on unknown env vars
    )

    # --- vLLM connection ---
    # Base URL of the vLLM OpenAI-compatible API
    vllm_base_url: str = "http://localhost:8000/v1"
    # Model name to request (must match what vLLM is serving)
    model: str = "Qwen/Qwen3-4B"
    # Which tool-call parser vLLM is using (hermes, qwen3_xml, etc.)
    tool_call_parser: str = "hermes"

    # --- Generation parameters ---
    # Temperature 0 = greedy decoding (most deterministic)
    temperature: float = 0.0
    # Max turns before giving up on a task
    max_turns: int = 15
    # Random seed for reproducibility (vLLM uses this for sampling)
    seed: int = 42

    # --- Feature flags (all off in Phase 1) ---
    # Add timestamps to the system prompt (Phase 3 experiment)
    realistic_volatile_header: bool = False

    # --- Telemetry ---
    # Whether to also send spans to an OTLP collector (Jaeger)
    otlp_enabled: bool = False
    # OTLP collector endpoint (only used if otlp_enabled=True)
    otlp_endpoint: str = "http://localhost:4317"

    # --- Paths ---
    # Where benchmark results are written
    results_dir: Path = Field(default=Path("bench/results"))

    # --- vLLM metrics scraping ---
    # Base URL for vLLM's Prometheus /metrics endpoint (not the /v1 API)
    vllm_metrics_url: str = "http://localhost:8000/metrics"
