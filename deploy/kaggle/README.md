# Kaggle dev job on one T4

`run_notebook.py` starts vLLM, waits for `/health`, runs the selected modes, and stops vLLM.
The default `SPECRT_RUN_MODE=probe,loop` runs:

- **probe**: the five-prompt streaming conformance probe (step 1.2), standalone (needs only `openai`);
- **loop**: one ShopDesk task per template through the serial loop (step 1.5 smoke), via `bench/loop_smoke.py`.

## Setup

Enable GPU and Internet in a Kaggle notebook, then check the hardware and Python version.

```python
!nvidia-smi
!python --version
```

Upload the repository with its layout intact: `src/`, `bench/`, `deploy/` and `tests/`
(at least `tests/conformance/`). Use a Python environment with the selected vLLM GPU wheel.
The loop mode also imports `specrt`, which needs `pydantic-settings`. vLLM does not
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

Options: `SPECRT_MODEL_REVISION` (repeat a checkpoint), `SPECRT_LOOP_PER_TEMPLATE`
(default 1, so 6 tasks), `SPECRT_LOOP_LATENCY_SCALE` (default 1.0).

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
| `metrics_{before,after}_{probe,loop}.txt` | `/metrics` snapshots around each mode |
| `conformance/*.jsonl` | Probe results with raw chunks |
| `loop/episodes.jsonl` | One line per task: check result, per-turn usage (including `cached_tokens`), transcript |
| `loop/chunks.jsonl` | Raw loop chunks, keyed by task ID |

The loop prints `cached_tokens reported on N/M turns`. N > 0 confirms
`--enable-prompt-tokens-details` works on the pinned vLLM. Pass/fail lines are smoke-test
outcomes, not benchmark results.
