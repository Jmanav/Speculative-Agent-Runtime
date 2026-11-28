# Phase 1 streaming probe on one T4

Enable GPU and Internet in a Kaggle notebook. Check the assigned hardware and Python version in a cell.

```python
!nvidia-smi
!python --version
```

Use the current working-tree copies of `deploy/kaggle/run_notebook.py` and `tests/conformance/probe_stream.py` with their directory structure intact. Run the following from the directory containing `deploy/` and `tests/`, using a Python environment with the selected vLLM GPU wheel and its dependencies.

```python
!CUDA_VISIBLE_DEVICES=0 python deploy/kaggle/run_notebook.py
```

The trial configuration uses `Qwen/Qwen3-4B-Instruct-2507`, the Hermes parser, FP16 and a 4,096-token context. The launcher resolves the checkpoint revision and uses it for both model and tokenizer. Set `SPECRT_MODEL_REVISION` to that SHA to repeat a run. Choose the wheel after checking the notebook driver and Python. For example, the v0.20.0 documentation lists T4 and describes its CUDA-specific wheels. Compatibility with the assigned notebook needs a live check. [vLLM installation](https://docs.vllm.ai/en/v0.20.0/getting_started/installation/gpu/) · [Model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

Save the run directory under `/kaggle/working/results/` before ending the session. It contains the startup log, environment metadata, metrics snapshots or errors, and conformance JSONL. Review each call's `window_to_last_payload_ns` alongside `window_to_stream_end_ns`. The latter includes any finish, usage and transport tail. Both are client observations. The correctness score covers the five fixed prompts, including the literal acknowledgment after a call. An end-of-message classification means the complete arguments arrived in the last substantive chunk the client observed. Per-call records retain differences within a multi-call turn.
