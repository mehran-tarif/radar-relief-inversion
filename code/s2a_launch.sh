#!/bin/bash
# S2a, everything in the registered order, one process, resumable.  bash s2a_launch.sh ROOT mps
set -euo pipefail
ROOT="$1"; DEV="$2"; cd "$ROOT/code"; PY="$ROOT/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 HF_HOME="$ROOT/hf" HF_HUB_OFFLINE=1
if pgrep -f run_stage1_rest.sh > /dev/null; then echo "STOP: stage 1 of idea 10 is still running"; exit 1; fi
"$PY" s2a_selftest.py
[ -f "$ROOT/data/S2a_work/gate_G0.json" ] || "$PY" s2a_data.py "$ROOT"
[ -f "$ROOT/data/S2a_work/gates_S2a.json" ] || "$PY" s2a_run.py "$ROOT" gates --device "$DEV"
"$PY" s2a_run.py "$ROOT" smoke --device "$DEV"
nohup nice -n 10 bash -c "'$PY' s2a_run.py '$ROOT' all --device '$DEV' && '$PY' s2a_analyze.py '$ROOT'" > "$ROOT/logs/run_s2a.log" 2>&1 &
PID=$!; echo "$PID" > "$ROOT/logs/run_s2a.pid"
nohup caffeinate -i -w "$PID" > /dev/null 2>&1 &
echo "started, pid $PID"
