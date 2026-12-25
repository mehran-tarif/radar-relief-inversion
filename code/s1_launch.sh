#!/usr/bin/env bash
# S1 main run, detached, low priority, one process. Mac or Linux.
# Run only after the smoke test and (on the Mac) after s1_check_device.py passed.
#   bash s1_launch.sh ROOT mps|cuda|cpu
# Finished batches are kept, so the same command continues a stopped run.
set -euo pipefail
R="$(cd "${1:?give ROOT}" && pwd)"
D="${2:?give the device}"
cd "$R/code"
if [ -f "$R/logs/run.pid" ] && kill -0 "$(cat "$R/logs/run.pid")" 2>/dev/null; then
  echo "already running, pid $(cat "$R/logs/run.pid")"; exit 1
fi
PRE="nohup nice -n 10"
command -v setsid > /dev/null && PRE="setsid $PRE"
$PRE bash -c '"$0" -u s1_run.py "$1" test --device "$2" && "$0" -u s1_run.py "$1" multi --device "$2" && "$0" -u s1_analyze.py "$1"' "$R/.venv/bin/python" "$R" "$D" \
  >> "$R/logs/run_test.log" 2>&1 < /dev/null &
echo $! > "$R/logs/run.pid"
# Mac: no idle sleep, only while this run lives.
if command -v caffeinate > /dev/null; then nohup caffeinate -i -w "$(cat "$R/logs/run.pid")" > /dev/null 2>&1 & fi
echo "started, pid $(cat "$R/logs/run.pid"), log $R/logs/run_test.log"
