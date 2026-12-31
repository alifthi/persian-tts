#!/usr/bin/env bash
# Start Orpheus training in the background, detached from the terminal.
# setsid + nohup keep the run alive after you log out.
# CUDA_VISIBLE_DEVICES="" keeps the run on the CPU even when a (too small) GPU is present.
#
# Log:   runs/orpheus-fa-cpu/train.log
# Stop:  kill -TERM $(cat runs/orpheus-fa-cpu/train.pid)
#        (train_orpheus.py finishes the current step, saves a checkpoint, then exits)
cd "$(dirname "$0")" || exit 1
export CUDA_VISIBLE_DEVICES=""
mkdir -p runs/orpheus-fa-cpu

setsid nohup .venv/bin/python scripts/train_orpheus.py -c configs/orpheus_fa_cpu_long.yaml \
    >> runs/orpheus-fa-cpu/train.log 2>&1 &
echo $! > runs/orpheus-fa-cpu/train.pid
echo "started, pid $(cat runs/orpheus-fa-cpu/train.pid)"
