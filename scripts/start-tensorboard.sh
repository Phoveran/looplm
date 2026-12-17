#!/usr/bin/env bash
set -euo pipefail

ROOT="/workspace/wuy/loop_transformer"
LOGDIR="${1:-$ROOT/runs/tensorboard}"
PORT="${2:-6006}"
HOST="${3:-127.0.0.1}"

cd "$ROOT"
mkdir -p "$LOGDIR"

PID_FILE="$LOGDIR/tensorboard.pid"
LOG_FILE="$LOGDIR/tensorboard.log"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "TensorBoard already running (PID $(cat "$PID_FILE")) at http://$HOST:$PORT/ logdir=$LOGDIR"
  exit 0
fi

setsid nohup "$ROOT/.envs/progen-loop-v01/bin/tensorboard" \
  --logdir "$LOGDIR" \
  --host "$HOST" \
  --port "$PORT" \
  --reload_interval 5 \
  --reload_multifile true \
  --samples_per_plugin scalars=30000 \
  > "$LOG_FILE" 2>&1 < /dev/null &

PID=$!
echo "$PID" > "$PID_FILE"
echo "Started TensorBoard (PID $PID) at http://$HOST:$PORT/ logdir=$LOGDIR"
echo "SSH tunnel: ssh -N -L $PORT:$HOST:$PORT dgx3"
