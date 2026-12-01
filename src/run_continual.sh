#!/usr/bin/env bash
# Start one continual-phase run, detached from the terminal.
#   usage: src/run_continual.sh <pretraining run dir> <out dir> [extra continual.py args]
#   stop:  kill $(cat <out dir>/pid)   (saves a checkpoint first)
#   resume: run the same command again
set -euo pipefail
cd "$(dirname "$0")/.."
init=$1; out=$2; shift 2
mkdir -p "$out"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Compile in this process. (The worker pool used to die here because the
# workers inherit sys.path and src/ then held a queue.py that shadowed the
# standard library; that file is now run_queue.py. Same speed either way.)
export TORCHINDUCTOR_COMPILE_THREADS=1
setsid nohup .venv/bin/python -I src/continual.py --init "$init" --out "$out" --compile "$@" \
  >> "$out/stdout.log" 2>&1 < /dev/null &
pid=$!
echo $pid > "$out/pid"
# Block system sleep for as long as this run is alive.
setsid nohup systemd-inhibit --what=sleep --who=continual.py --why="training $out" --mode=block \
  tail --pid=$pid -f /dev/null > /dev/null 2>&1 < /dev/null &
echo "continual $out: pid $pid, log $out/stdout.log"
