#!/usr/bin/env bash
# Train Persian VITS on a shared server without taking it over:
#   - CPU only, at most 16 cores (CPU_CORES)
#   - at most 32 GB RAM (RAM_LIMIT)
#   - low priority (nice), so other users' jobs come first
# The run is detached and survives logout. It resumes automatically from the last checkpoint.
#
# Usage:  scripts/run_server_train.sh [config] [key=value overrides...]
#         scripts/run_server_train.sh configs/server_cpu.yaml train.max_steps=200000
#         The config path is relative to the repo root, and must come first if you pass overrides.
# Log:    runs/server_train.log
# Stop:   kill -TERM $(cat runs/server_train.pid)    (saves a checkpoint, then exits)
cd "$(dirname "$0")/.." || exit 1

CONFIG="${1:-configs/server_cpu.yaml}"
shift || true
CPU_CORES=16
TORCH_THREADS=12   # must match train.num_threads in the config (the other 4 cores feed data)
RAM_LIMIT=32G

# CPU only, and keep every math library at our thread budget.
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$TORCH_THREADS
export MKL_NUM_THREADS=$TORCH_THREADS

# Pin the run to the first 16 cores.
LIMITS=(taskset -c "0-$((CPU_CORES - 1))" nice -n 10)

# Hard RAM cap with systemd: the run is killed if it goes above RAM_LIMIT.
# (The trainer itself saves and stops earlier, at train.max_ram_gb.)
# We only use it when all three hold:
#   1. systemd-run --user works
#   2. the memory controller is given to the user (otherwise MemoryMax is silently ignored)
#   3. lingering is on (otherwise systemd kills the run when you log out)
UID_NUM=$(id -u)
CONTROLLERS=/sys/fs/cgroup/user.slice/user-$UID_NUM.slice/user@$UID_NUM.service/cgroup.controllers
USE_SYSTEMD=yes
if ! command -v systemd-run > /dev/null || ! systemd-run --user --scope --quiet true 2> /dev/null; then
    echo "warning: systemd-run --user does not work here"
    USE_SYSTEMD=no
elif ! grep -qw memory "$CONTROLLERS" 2> /dev/null; then
    echo "warning: the cgroup memory controller is not available to your user"
    USE_SYSTEMD=no
elif ! loginctl show-user "$USER" -p Linger 2> /dev/null | grep -q "Linger=yes"; then
    echo "warning: lingering is off, so a systemd scope would die at logout"
    echo "         run 'loginctl enable-linger' (or ask an admin) to get the hard RAM cap"
    USE_SYSTEMD=no
fi

if [ "$USE_SYSTEMD" = yes ]; then
    LIMITS=(systemd-run --user --scope --quiet -p MemoryMax=$RAM_LIMIT -p MemorySwapMax=0 "${LIMITS[@]}")
else
    echo "warning: no hard RAM cap; only the trainer's own max_ram_gb check limits RAM"
fi

mkdir -p runs
setsid nohup "${LIMITS[@]}" .venv/bin/python scripts/train.py -c "$CONFIG" "$@" \
    >> runs/server_train.log 2>&1 &
echo $! > runs/server_train.pid
echo "started, pid $(cat runs/server_train.pid), log: runs/server_train.log"
