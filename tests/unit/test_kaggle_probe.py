import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from deploy.kaggle import run_notebook


def test_launch_records_checkpoint_and_visible_device(monkeypatch, tmp_path):
    hub = Mock()
    hub.model_info.return_value.sha = "abc123"
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    monkeypatch.setattr(run_notebook, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(run_notebook, "version", lambda _: "fixture")
    monkeypatch.setattr(run_notebook.subprocess, "check_output", lambda *a, **kw: "fixture GPU")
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
