#!/usr/bin/env bash
# Start one pretraining run, detached from the terminal.
#   usage: src/run_arm.sh <A|B|C> <seed> [extra train.py args]
#   stop:  kill $(cat runs/<arm>-s<seed>/pid)   (saves a checkpoint first)
#   resume: run the same command again; it picks up runs/<arm>-s<seed>/ckpt.pt
#   OUT=runs/<name> overrides the run directory (used by src/run_queue.py).
# Micro-batch only sets memory use; every arm trains on 2^19-token batches,
# and the same seed gives every arm the same data in the same order.
set -euo pipefail
cd "$(dirname "$0")/.."
arm=$1; seed=$2; shift 2
case $arm in
  A) shape=(--unique 3 --loops 1 --micro 8) ;;   # dense, iso-param
  B) shape=(--unique 3 --loops 4 --micro 4) ;;   # looped
  C) shape=(--unique 12 --loops 1 --micro 4) ;;  # dense, iso-depth (GPT-2 small)
  *) echo "arm must be A, B or C" >&2; exit 1 ;;
esac
out=${OUT:-runs/$arm-s$seed}
mkdir -p "$out"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
setsid nohup .venv/bin/python -I src/train.py --data data/fineweb-edu --out "$out" \
  "${shape[@]}" --seed "$seed" --warmup 100 --compile --ckpt-every 100 "$@" >> "$out/stdout.log" 2>&1 < /dev/null &
pid=$!
echo $pid > "$out/pid"
# Block system sleep (idle auto-suspend etc.) for as long as this run is alive.
setsid nohup systemd-inhibit --what=sleep --who=train.py --why="training $out" --mode=block \
  tail --pid=$pid -f /dev/null > /dev/null 2>&1 < /dev/null &
echo "arm $arm seed $seed: pid $pid, log $out/stdout.log"
