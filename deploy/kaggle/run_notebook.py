"""Kaggle dev job: start vLLM -> /health poll -> run probe/runner -> stop vLLM.

Run as a separate Python process from the checked-out repository, using the
Kaggle environment with the selected vLLM build and compatible OpenAI client.
Example notebook invocation: !python deploy/kaggle/run_notebook.py

phases.md Compute plan — "Kaggle as the primary dev environment."
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]

# ──────────────────────────────────────────────────────────────────
# CONFIGURATION — edit these for your run
# ──────────────────────────────────────────────────────────────────

# Model to serve (must fit in Kaggle T4's 16 GB)
MODEL = os.environ.get("SPECRT_MODEL", "Qwen/Qwen3-4B-Instruct-2507")

# Tool-call parser (must match the model's format)
PARSER = os.environ.get("SPECRT_PARSER", "hermes")

# Max context length (lower = less GPU memory used for KV cache)
MAX_MODEL_LEN = int(os.environ.get("SPECRT_MAX_MODEL_LEN", "4096"))

# GPU memory fraction vLLM can use
GPU_MEM_UTIL = float(os.environ.get("SPECRT_GPU_MEM_UTIL", "0.90"))

# Server port (localhost only — Kaggle doesn't allow external access)
PORT = 8000
BASE_URL = f"http://localhost:{PORT}/v1"

# How long to wait for vLLM to start (seconds)
HEALTH_TIMEOUT = 300  # 5 minutes — model download can be slow

# What to run, comma-separated, in order:
#   probe  five-prompt streaming conformance probe (step 1.2)
#   loop   ShopDesk tasks through the serial loop (step 1.5 smoke)
#   bench  benchmark runner (step 1.8) on SPECRT_BENCH_CONFIG, cassettes recorded
RUN_MODE = os.environ.get("SPECRT_RUN_MODE", "probe,bench")
# Loop smoke: tasks per template (6 templates) and injected-latency multiplier
LOOP_PER_TEMPLATE = int(os.environ.get("SPECRT_LOOP_PER_TEMPLATE", "1"))
LOOP_LATENCY_SCALE = float(os.environ.get("SPECRT_LOOP_LATENCY_SCALE", "1.0"))
# Bench: runner config (repo-relative or absolute) and optional deadline in seconds
BENCH_CONFIG = os.environ.get("SPECRT_BENCH_CONFIG", "bench/configs/p1_baseline_smoke.yaml")
BENCH_DEADLINE_S = os.environ.get("SPECRT_BENCH_DEADLINE_S")

# Output directory
OUTPUT_DIR = Path(os.environ.get("SPECRT_OUTPUT_DIR", "/kaggle/working/results")) / str(
    time.time_ns()
)

# ──────────────────────────────────────────────────────────────────
# PROVENANCE — which code produced this run
# ──────────────────────────────────────────────────────────────────


def _load_provenance() -> ModuleType:
    """Load src/specrt/provenance.py by path. It is stdlib-only, and loading it this way
    does not import the `specrt` package (whose __init__ needs pydantic-settings), so
    the launcher still works before `specrt`'s dependencies are installed. The runner
    imports the same file, so env.json `source` blocks agree."""
    path = REPO_ROOT / "src" / "specrt" / "provenance.py"
    spec = importlib.util.spec_from_file_location("_specrt_provenance", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_provenance = _load_provenance()
# tree_sha256(directory) -> content hash of a source tree (CRLF-normalized, no __pycache__)
tree_sha256 = _provenance.tree_sha256


def source_provenance(root: Path = REPO_ROOT) -> dict[str, object]:
    """Git SHA when the code is a git checkout, else SPECRT_GIT_SHA (git's stderr is
    silenced: "not a git repository" is the expected path on Kaggle), plus src_sha256."""
    info: dict[str, object] = _provenance.source_provenance(root)
    return info


# ──────────────────────────────────────────────────────────────────
# vLLM LIFECYCLE — start, health-check, stop
# ──────────────────────────────────────────────────────────────────


def start_vllm() -> subprocess.Popen[bytes]:
    """Start vLLM as a background subprocess.

    Returns the Popen handle so we can stop it later.
    Logs are redirected to a file so they don't flood the notebook.
    """
    log_file = OUTPUT_DIR / "vllm_server.log"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import model_info

    revision = model_info(MODEL, revision=os.environ.get("SPECRT_MODEL_REVISION", "main")).sha
    if not revision:
        raise ValueError(f"Could not resolve checkpoint revision for {MODEL}")
    global SERVED_REVISION
    SERVED_REVISION = revision
    visible_device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    device_env = {**os.environ, "CUDA_VISIBLE_DEVICES": visible_device}
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        MODEL,
        "--revision",
        revision,
        "--tokenizer-revision",
        revision,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        PARSER,
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(GPU_MEM_UTIL),
        "--dtype",
        "half",
        "--seed",
        "42",
        # Report usage.prompt_tokens_details.cached_tokens (needed by steps 1.6 and 3).
        "--enable-prompt-tokens-details",
        # Use vLLM's neutral sampling defaults instead of the checkpoint's
        # generation_config.json, so each request fully defines its decoding.
        "--generation-config",
        "vllm",
    ]

    print(f"Starting vLLM: {MODEL} (parser={PARSER}, max_len={MAX_MODEL_LEN})")
    print(f"Log file: {log_file}")

    gpu_info = subprocess.check_output(["nvidia-smi"], text=True)
    metadata = {
        "environment": "development / Kaggle / exploratory",
        "model": MODEL,
        "revision": revision,
        "parser": PARSER,
        "command": cmd,
        "CUDA_VISIBLE_DEVICES": visible_device,
        "nvidia_smi": gpu_info,
        "python": sys.version,
        "packages": {p: version(p) for p in ("vllm", "torch", "transformers", "openai")},
        "temperature": 0,
        "seed": 42,
        "chat_template": "checkpoint default",
        "generation_config": "vllm",
        "source": source_provenance(),
        "run_mode": RUN_MODE,
    }
    (OUTPUT_DIR / "env.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with log_file.open("w") as log_fh:
        proc = subprocess.Popen(
            cmd,
            env=device_env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            # Start in a new process group so we can kill it cleanly
            preexec_fn=os.setsid if hasattr(os, "setsid") else None,
        )

    print(f"vLLM PID: {proc.pid}")
    return proc


def wait_for_health(
    timeout_s: int = HEALTH_TIMEOUT, proc: subprocess.Popen[bytes] | None = None
) -> bool:
    """Poll vLLM's /health endpoint until it responds or we time out.

    Returns True if healthy, False if timed out.
    """
    health_url = f"http://localhost:{PORT}/health"
    start = time.time()
    attempt = 0

    print(f"Waiting for vLLM health at {health_url} (timeout={timeout_s}s) ...")

    while time.time() - start < timeout_s:
        if proc is not None and proc.poll() is not None:
            return False
        attempt += 1
        try:
            # Simple HTTP GET — no dependencies needed
            with urllib.request.urlopen(health_url, timeout=5) as response:
                if response.status == 200:
                    elapsed = time.time() - start
                    print(f"vLLM is healthy after {elapsed:.1f}s ({attempt} attempts)")
                    return True
        except (urllib.error.URLError, ConnectionRefusedError, OSError):
            pass  # server not ready yet

        # Print progress every 30 seconds
        elapsed = time.time() - start
        if attempt % 6 == 0:  # every ~30s (5s sleep × 6)
            print(f"  Still waiting... {elapsed:.0f}s elapsed")

        time.sleep(5)

    print(f"TIMEOUT: vLLM did not become healthy in {timeout_s}s")
    return False


def stop_vllm(proc: subprocess.Popen[bytes]) -> None:
    """Stop the vLLM subprocess gracefully, then force-kill if needed."""
    print("Stopping vLLM...")

    if proc.poll() is not None:
        print(f"vLLM already exited with code {proc.returncode}")
        return

    try:
        # Try graceful shutdown first (SIGTERM)
        if hasattr(os, "killpg"):
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()

        # Wait up to 15 seconds for graceful shutdown
        proc.wait(timeout=15)
        print("vLLM stopped gracefully.")
    except subprocess.TimeoutExpired:
        # Force kill
        print("Force-killing vLLM...")
        if hasattr(os, "killpg"):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:
            proc.kill()
        proc.wait()
        print("vLLM force-killed.")


# ──────────────────────────────────────────────────────────────────
# RUN TASKS — probe or benchmark
# ──────────────────────────────────────────────────────────────────


def save_metrics(stage: str) -> None:
    try:
        with urllib.request.urlopen(f"http://localhost:{PORT}/metrics", timeout=5) as response:
            (OUTPUT_DIR / f"metrics_{stage}.txt").write_bytes(response.read())
    except OSError as exc:
        (OUTPUT_DIR / f"metrics_{stage}.error.txt").write_text(str(exc), encoding="utf-8")


def run_probe() -> None:
    """Run the conformance probe (step 1.2).

    Imports and runs the probe directly — no subprocess needed since
    it's pure Python + async HTTP calls.
    """
    import asyncio

    add_repo_to_path()
    from tests.conformance.probe_stream import run_all_probes

    asyncio.run(
        run_all_probes(
            base_url=BASE_URL,
            model=MODEL,
            parser=PARSER,
            output_dir=OUTPUT_DIR / "conformance",
        )
    )


def add_repo_to_path() -> None:
    """Make `tests.*`, `bench.*` (repo root) and `specrt` (src layout) importable."""
    for path in (REPO_ROOT, REPO_ROOT / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def check_imports(modes: list[str]) -> None:
    """Fail before starting vLLM (and spending GPU time) if a mode cannot import."""
    add_repo_to_path()
    modules = {"loop": "bench.loop_smoke", "bench": "bench.runner"}
    for mode in modes:
        if mode not in modules:
            continue
        try:
            importlib.import_module(modules[mode])
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot import {modules[mode]} for mode {mode!r} ({exc}). Upload src/ and "
                "bench/ with the repo layout intact, and install missing packages, for "
                'example: pip install "pydantic-settings>=2.7,<3"'
            ) from exc
    if "bench" in modes and not bench_config_path().is_file():
        raise RuntimeError(f"SPECRT_BENCH_CONFIG not found: {bench_config_path()}")


def check_loop_imports() -> None:
    check_imports(["loop"])


def run_loop() -> None:
    """Run one task per ShopDesk template through the serial loop (step 1.5 smoke)."""
    import asyncio

    add_repo_to_path()
    from bench.loop_smoke import run_smoke

    asyncio.run(
        run_smoke(
            BASE_URL,
            MODEL,
            OUTPUT_DIR,
            per_template=LOOP_PER_TEMPLATE,
            latency_scale=LOOP_LATENCY_SCALE,
        )
    )


SERVED_REVISION: str | None = None


def bench_config_path() -> Path:
    path = Path(BENCH_CONFIG)
    return path if path.is_absolute() else REPO_ROOT / path


def gpu_name() -> str | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    names = out.strip().splitlines()
    return names[0].strip() if names else None


def bench_argv() -> list[str]:
    """Runner arguments: results in <OUTPUT_DIR>/bench/ (the ADR 0006 run directory)."""
    argv = ["--config", str(bench_config_path()), "--results-dir", str(OUTPUT_DIR)]
    argv += ["--run-id", "bench"]
    if BENCH_DEADLINE_S:
        argv += ["--deadline-s", BENCH_DEADLINE_S]
    return argv


def bench_env() -> dict[str, str]:
    """What the runner reads: the served model and parser, and cassette meta
    (the server runs --dtype half, so dtype is float16)."""
    env = {
        "SPECRT_VLLM_BASE_URL": BASE_URL,
        "SPECRT_MODEL": MODEL,
        "SPECRT_TOOL_CALL_PARSER": PARSER,
        "SPECRT_DTYPE": "float16",
    }
    if SERVED_REVISION:
        env["SPECRT_MODEL_REVISION"] = SERVED_REVISION
    gpu = gpu_name()
    if gpu:
        env["SPECRT_GPU_NAME"] = gpu
    with contextlib.suppress(PackageNotFoundError):  # the runner also asks /version
        env["SPECRT_VLLM_VERSION"] = version("vllm")
    return env


def run_bench() -> None:
    """Run the step 1.8 runner on SPECRT_BENCH_CONFIG against the launched server."""
    add_repo_to_path()
    from bench import runner

    os.environ.update(bench_env())
    code = runner.main(bench_argv())
    print(f"Benchmark runner exited with code {code}; run directory: {OUTPUT_DIR / 'bench'}")
    if code != runner.EXIT_OK:
        raise RuntimeError(f"benchmark runner exited with code {code}")


# ──────────────────────────────────────────────────────────────────
# MAIN — the full start -> run -> stop sequence
# ──────────────────────────────────────────────────────────────────


def main() -> None:
    """Full Kaggle job: start vLLM, run task, stop vLLM."""
    proc = None
    modes = [m.strip() for m in RUN_MODE.split(",") if m.strip()]
    unknown = sorted(set(modes) - {"probe", "loop", "bench"})
    if unknown:
        raise ValueError(f"Unknown run mode(s): {unknown}")
    check_imports(modes)

    try:
        # 1. Start vLLM in the background
        proc = start_vllm()

        # 2. Wait for it to be healthy
        if not wait_for_health(proc=proc):
            print("\nFailed to start vLLM. Check the log file for errors:")
            log_file = OUTPUT_DIR / "vllm_server.log"
            if log_file.exists():
                # Print last 50 lines of the log
                lines = log_file.read_text().splitlines()
                print("\n".join(lines[-50:]))
            raise RuntimeError("vLLM failed the readiness check")

        # 3. Run the configured task
        print(f"\n{'=' * 60}")
        print(f"Running: {RUN_MODE}")
        print(f"{'=' * 60}\n")

        # Metrics snapshots bracket each mode, so per-mode counter deltas stay separable.
        for mode in modes:
            print(f"--- {mode} ---")
            save_metrics(f"before_{mode}")
            {"probe": run_probe, "loop": run_loop, "bench": run_bench}[mode]()
            save_metrics(f"after_{mode}")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        print(f"\nError: {e}")
        raise
    finally:
        # 4. Always stop vLLM
        if proc is not None:
            stop_vllm(proc)

    print("\nDone! Results in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
