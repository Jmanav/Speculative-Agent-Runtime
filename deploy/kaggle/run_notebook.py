"""Kaggle dev job: start vLLM -> /health poll -> run probe/runner -> stop vLLM.

Run as a separate Python process from the checked-out repository, using the
Kaggle environment with the selected vLLM build and compatible OpenAI client.
Example notebook invocation: !python deploy/kaggle/run_notebook.py

phases.md Compute plan — "Kaggle as the primary dev environment."
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from importlib.metadata import version
from pathlib import Path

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

# What to run: "probe" (conformance test) or "bench" (benchmark runner)
RUN_MODE = os.environ.get("SPECRT_RUN_MODE", "probe")

# Output directory
OUTPUT_DIR = Path(os.environ.get("SPECRT_OUTPUT_DIR", "/kaggle/working/results")) / str(
    time.time_ns()
)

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

    # Add the repo root to sys.path so we can import the probe
    repo_root = Path(__file__).resolve().parent.parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from tests.conformance.probe_stream import run_all_probes

    asyncio.run(
        run_all_probes(
            base_url=BASE_URL,
            model=MODEL,
            parser=PARSER,
            output_dir=OUTPUT_DIR / "conformance",
        )
    )


def run_bench() -> None:
    """Run the benchmark runner (step 1.8 — implemented later)."""
    print("Benchmark runner not yet implemented (step 1.8)")
    print("For now, use run_probe() to test conformance.")


# ──────────────────────────────────────────────────────────────────
# MAIN — the full start -> run -> stop sequence
# ──────────────────────────────────────────────────────────────────


def main() -> None:
    """Full Kaggle job: start vLLM, run task, stop vLLM."""
    proc = None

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

        if RUN_MODE == "probe":
            save_metrics("before")
            run_probe()
            save_metrics("after")
        elif RUN_MODE == "bench":
            run_bench()
        else:
            print(f"Unknown run mode: {RUN_MODE}")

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
