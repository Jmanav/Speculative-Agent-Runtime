import json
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
