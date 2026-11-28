#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────
# One benchmark job (phases.md step 1.8):
#   start vLLM -> poll /health -> runner --deadline-s (warmups included) -> stop vLLM
#   -> requeue on runner exit code 3, if the scheduler allows.
#
# Resumable: rerun with the same SPECRT_RUN_ID and the runner skips completed episodes.
# The scheduler is not known yet (phases.md Q2), so requeueing is a marked hook below.
#
# Environment (all optional):
#   SPECRT_BENCH_CONFIG      runner config        (default bench/configs/p1_baseline_main.yaml)
#   SPECRT_RUN_ID            run id = results dir (default $SLURM_JOB_ID, else a UTC timestamp)
#   SPECRT_RESULTS_DIR       results root         (default bench/results)
#   SPECRT_JOB_WALL_S        job wall time in s   (default 14400; set it from the scheduler)
#   SPECRT_DEADLINE_MARGIN_S safety margin in s   (default 900: vLLM stop, copy-out, slack)
#   SPECRT_HEALTH_TIMEOUT_S  wait for /health     (default 1200: model download/compile)
#   SPECRT_PYTHON            interpreter          (default python)
#   SPECRT_SERVE_SCRIPT      server launcher      (default deploy/h100/vllm_serve.sh)
#   SPECRT_REQUEUE_CMD       command run on exit 3 (default: none, see requeue_job)
#   SPECRT_RUNNER_ARGS       extra runner arguments, word-split (e.g. "--max-episodes 10")
#   plus vllm_serve.sh's SPECRT_MODEL, SPECRT_PARSER, SPECRT_PORT, ...
#
# Exit code: the runner's (0 done, 2 config, 3 requeue, 4 server unreachable), or 5 if
# vLLM never became healthy.
# ──────────────────────────────────────────────────────────────────
set -euo pipefail

JOB_START_S=$(date +%s)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${SPECRT_PYTHON:-python}"
CONFIG="${SPECRT_BENCH_CONFIG:-bench/configs/p1_baseline_main.yaml}"
RUN_ID="${SPECRT_RUN_ID:-${SLURM_JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}}"
RESULTS_DIR="${SPECRT_RESULTS_DIR:-bench/results}"
JOB_WALL_S="${SPECRT_JOB_WALL_S:-14400}"
MARGIN_S="${SPECRT_DEADLINE_MARGIN_S:-900}"
HEALTH_TIMEOUT_S="${SPECRT_HEALTH_TIMEOUT_S:-1200}"
SERVE_SCRIPT="${SPECRT_SERVE_SCRIPT:-deploy/h100/vllm_serve.sh}"
export SPECRT_PORT="${SPECRT_PORT:-8000}"
export SPECRT_HOST="${SPECRT_HOST:-127.0.0.1}"  # the runner is in the same job
export SPECRT_VLLM_BASE_URL="http://127.0.0.1:${SPECRT_PORT}/v1"
# The runner's model/parser must match the server's (vllm_serve.sh reads SPECRT_PARSER).
export SPECRT_TOOL_CALL_PARSER="${SPECRT_TOOL_CALL_PARSER:-${SPECRT_PARSER:-hermes}}"
export SPECRT_PARSER="$SPECRT_TOOL_CALL_PARSER"
if [[ -n "${SPECRT_MODEL:-}" ]]; then export SPECRT_MODEL; fi
# Prefix-cache reset between arms (POST /reset_prefix_cache) may need vLLM's dev mode;
# unverified on 0.10.2. Phase 1 has one arm, so it is left off:
# export VLLM_SERVER_DEV_MODE=1

RUN_DIR="$RESULTS_DIR/$RUN_ID"
mkdir -p "$RUN_DIR"
VLLM_LOG="$RUN_DIR/vllm_server.$(date -u +%Y%m%dT%H%M%SZ).log"
VLLM_PID=""
RUNNER_PID=""

log() { echo "[job_bench $(date -u +%H:%M:%S)] $*"; }

stop_vllm() {
    if [[ -z "$VLLM_PID" ]] || ! kill -0 "$VLLM_PID" 2>/dev/null; then
        return 0
    fi
    log "stopping vLLM (pid $VLLM_PID)"
    # The server was started in its own session when setsid exists: signal the group,
    # so engine worker processes go too.
    kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
        kill -0 "$VLLM_PID" 2>/dev/null || break
        sleep 1
    done
    if kill -0 "$VLLM_PID" 2>/dev/null; then
        log "vLLM did not exit in 30 s; killing"
        kill -KILL -- "-$VLLM_PID" 2>/dev/null || kill -KILL "$VLLM_PID" 2>/dev/null || true
    fi
    wait "$VLLM_PID" 2>/dev/null || true
    VLLM_PID=""
}

on_signal() {
    # The scheduler is ending the job: let the runner finish or abandon its episode
    # (it exits 3), then the EXIT trap stops vLLM.
    log "received a stop signal; forwarding SIGTERM to the runner"
    if [[ -n "$RUNNER_PID" ]]; then
        kill -TERM "$RUNNER_PID" 2>/dev/null || true
    fi
}

trap stop_vllm EXIT
trap on_signal TERM INT

requeue_job() {
    # ───── REQUEUE HOOK (scheduler unknown, phases.md Q2) ─────
    # Set SPECRT_REQUEUE_CMD to the scheduler's requeue command, for example
    #   SLURM:  SPECRT_REQUEUE_CMD='scontrol requeue "$SLURM_JOB_ID"'
    #   PBS:    SPECRT_REQUEUE_CMD='qsub "$PBS_JOBNAME.pbs"'   (resubmit; same SPECRT_RUN_ID)
    # The new job must get the same SPECRT_RUN_ID to resume this run.
    # Caution: if the runner exits 3 before completing any episode, the job wall time
    # is shorter than one episode plus the margin, and requeueing will not help.
    if [[ -n "${SPECRT_REQUEUE_CMD:-}" ]]; then
        log "requeue: $SPECRT_REQUEUE_CMD"
        eval "$SPECRT_REQUEUE_CMD"
    else
        log "runner asked for a requeue (exit 3), but SPECRT_REQUEUE_CMD is not set;"
        log "resubmit this job with SPECRT_RUN_ID=$RUN_ID to resume"
    fi
}

count_done() {
    if [[ -f "$RUN_DIR/episodes.jsonl" ]]; then wc -l <"$RUN_DIR/episodes.jsonl" | tr -d ' '; else echo 0; fi
}

# 1. Start vLLM in the background (in its own session if possible).
log "run $RUN_ID, config $CONFIG; vLLM log: $VLLM_LOG"
if command -v setsid >/dev/null 2>&1; then
    setsid bash "$SERVE_SCRIPT" >"$VLLM_LOG" 2>&1 &
else
    bash "$SERVE_SCRIPT" >"$VLLM_LOG" 2>&1 &
fi
VLLM_PID=$!

# 2. Poll /health.
HEALTH_URL="http://127.0.0.1:${SPECRT_PORT}/health"
log "waiting for $HEALTH_URL (timeout ${HEALTH_TIMEOUT_S}s)"
HEALTH_START_S=$(date +%s)
until "$PYTHON" -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)' \
    "$HEALTH_URL" 2>/dev/null; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        log "vLLM exited during startup; last log lines:"
        tail -n 50 "$VLLM_LOG" || true
        exit 5
    fi
    if (($(date +%s) - HEALTH_START_S > HEALTH_TIMEOUT_S)); then
        log "vLLM not healthy after ${HEALTH_TIMEOUT_S}s"
        tail -n 50 "$VLLM_LOG" || true
        exit 5
    fi
    sleep 5
done
log "vLLM healthy after $(($(date +%s) - HEALTH_START_S))s"

# 3. Run the runner (it runs the warmup episodes first) with the remaining wall time.
DEADLINE_S=$((JOB_WALL_S - ($(date +%s) - JOB_START_S) - MARGIN_S))
if ((DEADLINE_S < 1)); then DEADLINE_S=1; fi
DONE_BEFORE=$(count_done)
log "runner deadline ${DEADLINE_S}s (wall ${JOB_WALL_S}s, margin ${MARGIN_S}s)"
# shellcheck disable=SC2086  # SPECRT_RUNNER_ARGS is meant to be word-split
"$PYTHON" -m bench.runner --config "$CONFIG" --run-id "$RUN_ID" --results-dir "$RESULTS_DIR" \
    --deadline-s "$DEADLINE_S" ${SPECRT_RUNNER_ARGS:-} &
RUNNER_PID=$!
set +e
wait "$RUNNER_PID"
RC=$?
if ((RC > 128)) && kill -0 "$RUNNER_PID" 2>/dev/null; then
    # `wait` was interrupted by our signal trap; wait for the runner's real exit code.
    wait "$RUNNER_PID"
    RC=$?
fi
set -e
RUNNER_PID=""
log "runner exited with $RC; summary lines: $DONE_BEFORE -> $(count_done)"

# 4. Stop vLLM (also done by the EXIT trap on any error path).
stop_vllm

# 5. Requeue on exit code 3.
if ((RC == 3)); then
    requeue_job
fi
exit "$RC"
