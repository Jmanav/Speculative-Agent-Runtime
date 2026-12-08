import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deploy.kaggle import run_notebook


def no_git(cmd, **kwargs):
    if cmd[0] == "nvidia-smi":
        return "fixture GPU"
    raise subprocess.CalledProcessError(128, cmd)  # no .git, as in a Kaggle upload


def test_launch_records_checkpoint_and_visible_device(monkeypatch, tmp_path):
    hub = Mock()
    hub.model_info.return_value.sha = "abc123"
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    monkeypatch.setenv("SPECRT_GIT_SHA", "deadbeef")
    monkeypatch.setattr(run_notebook, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(run_notebook, "version", lambda _: "fixture")
    monkeypatch.setattr(run_notebook.subprocess, "check_output", no_git)
    spawn = Mock(return_value=SimpleNamespace(pid=1))
    monkeypatch.setattr(run_notebook.subprocess, "Popen", spawn)

    run_notebook.start_vllm()
    env = json.loads((tmp_path / "env.json").read_text(encoding="utf-8"))
    command = spawn.call_args.args[0]
    assert env["command"] == command
    assert command[command.index("--revision") + 1] == env["revision"] == "abc123"
    assert command[command.index("--tokenizer-revision") + 1] == env["revision"]
    assert spawn.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert spawn.call_args.kwargs["stdout"].closed
    assert "--enable-prompt-tokens-details" in command
    assert command[command.index("--generation-config") + 1] == "vllm"
    source = env["source"]
    assert (source["git_sha"], source["git_source"], source["git_dirty"]) == (
        "deadbeef",
        "env",
        None,
    )
    assert source["src_sha256"] == run_notebook.tree_sha256(run_notebook.REPO_ROOT / "src")


def test_tree_hash_ignores_line_endings_and_pycache(tmp_path):
    lf, crlf = tmp_path / "lf", tmp_path / "crlf"
    for root, text in ((lf, b"a = 1\nb = 2\n"), (crlf, b"a = 1\r\nb = 2\r\n")):
        (root / "pkg" / "__pycache__").mkdir(parents=True)
        (root / "pkg" / "m.py").write_bytes(text)
    (crlf / "pkg" / "__pycache__" / "m.pyc").write_bytes(b"junk")
    assert run_notebook.tree_sha256(lf) == run_notebook.tree_sha256(crlf)
    (lf / "pkg" / "m.py").write_bytes(b"a = 2\n")
    assert run_notebook.tree_sha256(lf) != run_notebook.tree_sha256(crlf)
    assert run_notebook.tree_sha256(tmp_path / "missing") is None


def test_unknown_run_mode_fails_before_starting_vllm(monkeypatch):
    monkeypatch.setattr(run_notebook, "RUN_MODE", "probe,typo")
    monkeypatch.setattr(run_notebook, "start_vllm", Mock(side_effect=AssertionError("started")))
    with pytest.raises(ValueError, match="typo"):
        run_notebook.main()


def test_loop_imports_resolve_from_the_repo_layout():
    run_notebook.check_loop_imports()


def test_launcher_and_runner_share_one_provenance_implementation(monkeypatch):
    from specrt import provenance

    assert run_notebook.tree_sha256(run_notebook.REPO_ROOT / "src") == provenance.tree_sha256(
        provenance.REPO_ROOT / "src"
    )
    monkeypatch.setattr(run_notebook.subprocess, "check_output", no_git)
    monkeypatch.delenv("SPECRT_GIT_SHA", raising=False)
    assert run_notebook.source_provenance() == provenance.source_provenance()


def test_git_stderr_is_silenced(monkeypatch):
    seen = []

    def record(cmd, **kwargs):
        seen.append(kwargs.get("stderr"))
        raise subprocess.CalledProcessError(128, cmd)

    monkeypatch.setattr(run_notebook.subprocess, "check_output", record)
    run_notebook.source_provenance()
    assert seen == [subprocess.DEVNULL]


def test_default_modes_are_probe_then_bench(monkeypatch):
    import importlib

    monkeypatch.delenv("SPECRT_RUN_MODE", raising=False)
    source = (run_notebook.REPO_ROOT / "deploy" / "kaggle" / "run_notebook.py").read_text("utf-8")
    assert 'os.environ.get("SPECRT_RUN_MODE", "probe,bench")' in source
    assert importlib.import_module("deploy.kaggle.run_notebook") is run_notebook


def test_bench_mode_runs_the_runner_on_the_smoke_config(monkeypatch, tmp_path):
    from bench import runner

    monkeypatch.setattr(run_notebook, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(run_notebook, "SERVED_REVISION", "abc123")
    monkeypatch.setattr(run_notebook, "gpu_name", lambda: "Tesla T4")
    calls = []
    monkeypatch.setattr(runner, "main", lambda argv: calls.append(argv) or runner.EXIT_OK)
    for name in ("SPECRT_VLLM_BASE_URL", "SPECRT_MODEL", "SPECRT_MODEL_REVISION", "SPECRT_DTYPE",
                 "SPECRT_GPU_NAME", "SPECRT_TOOL_CALL_PARSER", "SPECRT_VLLM_VERSION"):  # fmt: skip
        monkeypatch.setenv(name, "")  # registers the original state for undo
        monkeypatch.delenv(name)

    run_notebook.run_bench()
    (argv,) = calls
    config = run_notebook.REPO_ROOT / "bench" / "configs" / "p1_baseline_smoke.yaml"
    assert argv == ["--config", str(config), "--results-dir", str(tmp_path), "--run-id", "bench"]
    assert os.environ["SPECRT_VLLM_BASE_URL"] == run_notebook.BASE_URL
    assert os.environ["SPECRT_MODEL"] == run_notebook.MODEL
    assert os.environ["SPECRT_TOOL_CALL_PARSER"] == run_notebook.PARSER
    assert (os.environ["SPECRT_MODEL_REVISION"], os.environ["SPECRT_DTYPE"]) == (
        "abc123",
        "float16",
    )
    assert os.environ["SPECRT_GPU_NAME"] == "Tesla T4"
    # The smoke config records cassettes, so the Kaggle run yields replayable traffic.
    assert runner.load_config(config, env={}).run.record_cassettes is True

    monkeypatch.setattr(runner, "main", lambda argv: runner.EXIT_REQUEUE)
    with pytest.raises(RuntimeError, match="code 3"):
        run_notebook.run_bench()


def test_bench_imports_and_config_are_checked_before_starting_vllm(monkeypatch):
    run_notebook.check_imports(["probe", "loop", "bench"])
    monkeypatch.setattr(run_notebook, "BENCH_CONFIG", "bench/configs/missing.yaml")
    monkeypatch.setattr(run_notebook, "RUN_MODE", "probe,bench")
    monkeypatch.setattr(run_notebook, "start_vllm", Mock(side_effect=AssertionError("started")))
    with pytest.raises(RuntimeError, match="SPECRT_BENCH_CONFIG"):
        run_notebook.main()
