"""Smoke test: the package imports and exposes a version + core types."""

import specrt


def test_version() -> None:
    """The package has a version string."""
    assert isinstance(specrt.__version__, str)


def test_core_types_importable() -> None:
    """All core types are importable from the top-level package."""
    # These should all be re-exported from specrt.__init__
    assert specrt.SpecrtSettings is not None
    assert specrt.EpisodeRecord is not None
    assert specrt.ToolCall is not None
    assert specrt.ToolResult is not None
    assert specrt.TurnRecord is not None
    assert specrt.ToolDispatch is not None
    assert specrt.ToolOutcome is not None


def test_tool_dispatch_values() -> None:
    """ToolDispatch enum has the expected values."""
    assert specrt.ToolDispatch.POST_STREAM == "post_stream"
    assert specrt.ToolDispatch.EAGER == "eager"
    assert specrt.ToolDispatch.SPECULATIVE == "speculative"


def test_tool_outcome_values() -> None:
    """ToolOutcome enum has the expected values."""
    assert specrt.ToolOutcome.OK == "ok"
    assert specrt.ToolOutcome.ERROR == "error"
    assert specrt.ToolOutcome.TIMEOUT == "timeout"
    assert specrt.ToolOutcome.CANCELLED == "cancelled"


def test_settings_defaults() -> None:
    """SpecrtSettings loads with sensible defaults (no env vars needed)."""
    settings = specrt.SpecrtSettings()
    # Should have a default model and base URL
    assert "localhost" in settings.vllm_base_url
    assert settings.temperature == 0.0  # greedy decoding by default
    assert settings.max_turns == 15
    assert settings.otlp_enabled is False  # off by default
