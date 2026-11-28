# H100 job notes

Queue details are still unknown (phases.md Q2): scheduler, max job length, Docker or
Apptainer, pip access, Hugging Face access. Fill this in once they are known. The job
script is written so that only the marked requeue hook and the wall time depend on them.

## One job: `job_bench.sh`

```bash
SPECRT_RUN_ID=p1-main-01 SPECRT_JOB_WALL_S=14400 bash deploy/h100/job_bench.sh
```

1. Starts vLLM in the background with `vllm_serve.sh` (in its own session when `setsid`
   exists, so stopping it also stops its engine workers). The log goes to
   `bench/results/<run_id>/vllm_server.<UTC time>.log`.
2. Polls `http://127.0.0.1:$SPECRT_PORT/health` until it answers, the server exits, or
   `SPECRT_HEALTH_TIMEOUT_S` passes (exit 5).
3. Runs `python -m bench.runner --deadline-s D`, where
   D = `SPECRT_JOB_WALL_S` − time already used by this job − `SPECRT_DEADLINE_MARGIN_S`.
   The runner runs the config's warmup episodes first (tagged `warmup: true`), and
   before each episode it checks that the deadline leaves room for 1.5 × the p95
   episode time.
4. Stops vLLM (also on any error, through the EXIT trap).
5. On runner exit code 3, calls the **requeue hook** (`requeue_job`).

A SIGTERM or SIGINT to the job is forwarded to the runner. It finishes the current
episode within `sigterm_grace_s` (config, default 20 s) or abandons it, then exits 3.
Choose the scheduler's kill grace (for example SLURM `KillWait`) above that value.

| Variable | Default | Meaning |
|---|---|---|
| `SPECRT_BENCH_CONFIG` | `bench/configs/p1_baseline_main.yaml` | Runner config |
| `SPECRT_RUN_ID` | `$SLURM_JOB_ID`, else a UTC timestamp | Run directory name. **Reuse it to resume.** |
| `SPECRT_RESULTS_DIR` | `bench/results` | Results root |
| `SPECRT_JOB_WALL_S` | `14400` | Job wall time. Set it from the scheduler. |
| `SPECRT_DEADLINE_MARGIN_S` | `900` | Time kept for stopping vLLM and copying results |
| `SPECRT_HEALTH_TIMEOUT_S` | `1200` | Wait for `/health` (download and compile) |
| `SPECRT_REQUEUE_CMD` | unset | Command run on exit 3, for example `scontrol requeue "$SLURM_JOB_ID"` |
| `SPECRT_RUNNER_ARGS` | unset | Extra runner arguments, for example `--max-episodes 10` |
| `SPECRT_PYTHON`, `SPECRT_SERVE_SCRIPT` | `python`, `deploy/h100/vllm_serve.sh` | Interpreter and server launcher |
| `SPECRT_MODEL`, `SPECRT_PARSER`, `SPECRT_PORT` | see `vllm_serve.sh` | Passed to the server and the runner, so they match |

## Runner exit codes

| Code | Meaning | Job script |
|---|---|---|
| 0 | All episodes of the config are complete | done |
| 1 | Unexpected error (traceback), for example a tool bug | investigate |
| 2 | Config error, or a resume whose config or `src/` differs from the run directory | use a new run id or the original code/config |
| 3 | Deadline cannot fit another episode, or stopped by a signal | requeue hook |
| 4 | Server unreachable for `max_consecutive_connection_failures` attempts in a row | check `vllm_server.*.log` |
| 5 | (job script) vLLM never became healthy | check the log |

If a job exits 3 without completing any episode (the script prints
`summary lines: N -> N`), the wall time is too short for one episode plus the margin,
and requeueing will not help.

## Resuming and archiving

Rerun with the same `SPECRT_RUN_ID`. The runner skips episodes that have a summary line
in `episodes.jsonl`, repairs a line torn by a kill, and drops the spans, chunks and
metrics lines of episodes that never finished (see `bench/runner.py`). A resume refuses
to start (exit 2) if the config's episode-defining fields or the `src/` hash changed.

Archive each finished run as a tarball with its checksum and record it in
`docs/phase-log.md` (phases.md step 1.8). Results are not committed.

## Prefix-cache reset between arms

Between two arms the runner POSTs `/reset_prefix_cache` and records the HTTP status and
body in `runner_log.jsonl`. vLLM may only register that route with
`VLLM_SERVER_DEV_MODE=1`. This is **unverified on 0.10.2**: check the log on the first
multi-arm run. If the reset is not available, restart vLLM between arms (run each arm as
its own job) and record the restart. Phase 1 has a single arm, so the reset never fires.

## Not verified yet

- The job script was dry-run only in Git Bash on Windows, against a stub `/health`
  server and the oracle backend. It has not run on the H100 or under a real scheduler.
- The `setsid` process-group stop path has not been exercised (no `setsid` in Git Bash).
