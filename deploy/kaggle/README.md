# Kaggle dev job on one T4

`run_notebook.py` starts vLLM, waits for `/health`, runs the selected modes, and stops vLLM.
The default `SPECRT_RUN_MODE=probe,bench` runs:

- **probe**: the five-prompt streaming conformance probe (step 1.2), standalone (needs only `openai`);
- **bench**: the step 1.8 benchmark runner (`bench/runner.py`) on `SPECRT_BENCH_CONFIG`
  (default `bench/configs/p1_baseline_smoke.yaml`: one task per template, one repeat, one
  warmup, cassettes recorded), against the launched server.

`loop` (one task per template through `bench/loop_smoke.py`, the step 1.5 smoke) is still
available, for example `SPECRT_RUN_MODE=probe,loop`.

## Setup

Enable GPU and Internet in a Kaggle notebook, then check the hardware and Python version.

```python
!nvidia-smi
!python --version
```

Upload the repository with its layout intact: `src/`, `bench/`, `deploy/` and `tests/`
(at least `tests/conformance/`). Use a Python environment with the selected vLLM GPU wheel.
The loop and bench modes also import `specrt`, which needs `pydantic-settings`. vLLM does not
necessarily install it:

```python
!pip install "pydantic-settings>=2.7,<3"
```

The launcher checks these imports **before** starting vLLM, so a missing package fails
without spending GPU time.

## Run

Run from the directory that contains `deploy/`. Set `SPECRT_GIT_SHA` to the commit you
uploaded, because an upload usually has no `.git`. `env.json` also records `src_sha256`, a
content hash of `src/`. Compare it with the local value from
`python -c "from deploy.kaggle.run_notebook import tree_sha256; from pathlib import Path; print(tree_sha256(Path('src')))"`.

```python
!SPECRT_GIT_SHA=<commit> CUDA_VISIBLE_DEVICES=0 python deploy/kaggle/run_notebook.py
```

Options: `SPECRT_MODEL_REVISION` (repeat a checkpoint), `SPECRT_BENCH_CONFIG` (runner
config, repo-relative or absolute), `SPECRT_BENCH_DEADLINE_S` (optional runner deadline),
`SPECRT_LOOP_PER_TEMPLATE` (default 1, so 6 tasks), `SPECRT_LOOP_LATENCY_SCALE`
(default 1.0).

The bench mode passes the served model, parser and base URL to the runner, together with
the cassette metadata: revision (resolved at launch), dtype `float16` (the T4 runs
`--dtype half`), GPU name (`nvidia-smi`) and vLLM version. A cassette is only valid for
those four values (see the phase log). A runner exit code other than 0 fails the job
after vLLM is stopped.

The configuration uses `Qwen/Qwen3-4B-Instruct-2507`, the Hermes parser, FP16, a 4,096-token
context, `--enable-prompt-tokens-details` and `--generation-config vllm`. The launcher
resolves the checkpoint revision and uses it for both model and tokenizer.
[vLLM installation](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) ·
[Model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

## Outputs

Download `/kaggle/working/results/<run_id>/` before ending the session. Kaggle storage does not persist.

| File | Contents |
|---|---|
| `env.json` | Versions, GPU, exact server command, source provenance |
| `vllm_server.log` | Server startup and request log. Check it for flag errors. |
| `metrics_{before,after}_{mode}.txt` | `/metrics` snapshots around each mode |
| `conformance/*.jsonl` | Probe results with raw chunks |
| `loop/episodes.jsonl` | One line per task: check result, per-turn usage (including `cached_tokens`), transcript |
| `loop/chunks.jsonl` | Raw loop chunks, keyed by task ID |
| `bench/` | The runner's run directory (ADR 0006): `config.yaml`, `env.json`, `episodes.jsonl`, `spans.jsonl`, `chunks.jsonl`, `vllm_metrics.jsonl`, `runner_log.jsonl`, `cassettes/` |

To add a recorded real-model episode to the replay CI test, run
`python -m bench.runner --export-cassette <results>/bench <episode_key> tests/replay/cassettes`
locally on the downloaded run. It copies the cassette and its summary line, and
`tests/replay/test_replay_cassettes.py` picks it up automatically.

The loop prints `cached_tokens reported on N/M turns`. N > 0 confirms
`--enable-prompt-tokens-details` works on the pinned vLLM. A `null` on a single turn means
the server did not report it for that request: on 0.10.2 it can be missing on a
cold-cache first request even with the flag on. Pass/fail lines are smoke-test
outcomes, not benchmark results.
