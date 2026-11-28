#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────
# Single place for model, parser and vLLM flags.
# Used by job_bench.sh (H100) and referenced by deploy/kaggle/.
# phases.md step 1.2.
# ──────────────────────────────────────────────────────────────────
set -euo pipefail

# --- Model selection (change after conformance probe) ---
# Main model: used for benchmark runs
MODEL="${SPECRT_MODEL:-Qwen/Qwen3-4B}"

# Tool-call parser: must match the model's tool-call format
# Options: hermes, qwen3_xml, pythonic, mistral, llama3_json, jamba
PARSER="${SPECRT_PARSER:-hermes}"

# --- Resource limits ---
# Max context length in tokens (lower = less GPU memory for KV cache)
MAX_MODEL_LEN="${SPECRT_MAX_MODEL_LEN:-4096}"
# Fraction of GPU memory vLLM can use (leave headroom for PyTorch/CUDA overhead)
GPU_MEM_UTIL="${SPECRT_GPU_MEM_UTIL:-0.90}"

# --- Server settings ---
HOST="${SPECRT_HOST:-0.0.0.0}"
PORT="${SPECRT_PORT:-8000}"

# --- Optional: OTel tracing (uncomment after verifying flags on pinned version) ---
# OTEL_FLAGS="--otlp-traces-endpoint http://localhost:4317"
OTEL_FLAGS=""

echo "Starting vLLM: model=$MODEL parser=$PARSER max_len=$MAX_MODEL_LEN gpu_util=$GPU_MEM_UTIL"

exec python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --host "$HOST" \
    --port "$PORT" \
    --enable-auto-tool-choice \
    --tool-call-parser "$PARSER" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --dtype auto \
    --seed 42 \
    --trust-remote-code \
    $OTEL_FLAGS
# Notes:
# - --dtype auto: vLLM picks fp16 or bf16 based on GPU capability
# - --seed 42: fixed seed for reproducibility (greedy decoding)
# - --trust-remote-code: some models need custom code from HuggingFace
# - Prefix caching is ON by default in vLLM (verify on pinned version)
# - --enable-prompt-tokens-details: TODO verify if this flag exists on pinned version
