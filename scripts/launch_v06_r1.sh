#!/usr/bin/env bash
set -euo pipefail

ROOT="/workspace/wuy/loop_transformer"
PY="$ROOT/.envs/progen-loop-v01/bin/python"
SCRIPT="$ROOT/scripts/v06_loop_lab.py"

launch_job() {
  local host="$1"
  local gpu="$2"
  local name="$3"
  shift 3
  local run_dir="$ROOT/runs/v06/$name"
  local tb_run="v06/$name"
  local extra_args="$*"
  echo "[LAUNCH] host=$host gpu=$gpu run=$tb_run"
  ssh -o BatchMode=yes "$host" "mkdir -p '$run_dir' && cd '$ROOT' && \
    CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
    setsid nohup '$PY' -Bu '$SCRIPT' \
      --run-dir '$run_dir' \
      --tb-run '$tb_run' \
      --max-steps 3000 \
      --eval-every 600 \
      --log-every 100 \
      --save-checkpoints \
      $extra_args \
      > '$run_dir/train.log' 2>&1 < /dev/null & \
    echo \"  PID=\$! log=$run_dir/train.log\""
}

# --- dgx3 GPUs 4, 5, 6, 7 ---
launch_job dgx3 4 r1-01-k1-kd \
  --k 1 --lora-rank 0 \
  --ce-weight 0.1 --kd-weight 0.9 --kd-temp 1.0 --hidden-weight 0.0 \
  --backbone-lr 1e-4 --new-lr 3e-4 --tokens-per-microbatch 16384 --grad-accum 1

launch_job dgx3 5 r1-02-w2-k4-fixedgate \
  --core-lo 5 --core-hi 6 --k 4 --lora-rank 32 --lora-alpha 64 --lora-shared --no-depth-ln --alpha-init 0.0 \
  --ce-weight 0.1 --kd-weight 0.9 --kd-temp 1.0 --hidden-weight 0.0 \
  --backbone-lr 1e-4 --new-lr 3e-4 --tokens-per-microbatch 16384 --grad-accum 1 --eval-same-k1

launch_job dgx3 6 r1-03-w6-k3-rrt \
  --core-lo 3 --core-hi 8 --k 3 --lora-rank 32 --lora-alpha 64 --alpha-init 0.0 \
  --ce-weight 0.1 --kd-weight 0.9 --kd-temp 1.0 --hidden-weight 0.0 \
  --backbone-lr 1e-4 --new-lr 3e-4 --tokens-per-microbatch 16384 --grad-accum 1 --eval-same-k1

launch_job dgx3 7 r1-04-w6-k3-rrt-hid \
  --core-lo 3 --core-hi 8 --k 3 --lora-rank 32 --lora-alpha 64 --alpha-init 0.0 \
  --ce-weight 0.1 --kd-weight 0.9 --kd-temp 1.0 --hidden-weight 0.25 --hidden-proj-warmup 150 \
  --backbone-lr 1e-4 --new-lr 3e-4 --tokens-per-microbatch 16384 --grad-accum 1 --eval-same-k1

# --- dgx4 GPUs 4, 5, 6, 7 ---
launch_job dgx4 4 r1-05-w8-k3-rrt-hid \
  --core-lo 2 --core-hi 9 --k 3 --lora-rank 32 --lora-alpha 64 --alpha-init 0.0 \
  --ce-weight 0.1 --kd-weight 0.9 --kd-temp 1.0 --hidden-weight 0.25 --hidden-proj-warmup 150 \
  --backbone-lr 1e-4 --new-lr 3e-4 --tokens-per-microbatch 16384 --grad-accum 1 --eval-same-k1

launch_job dgx4 5 r1-06-w6-k4-rrt-hid \
  --core-lo 3 --core-hi 8 --k 4 --lora-rank 32 --lora-alpha 64 --alpha-init 0.0 \
  --ce-weight 0.1 --kd-weight 0.9 --kd-temp 1.0 --hidden-weight 0.25 --hidden-proj-warmup 150 \
  --backbone-lr 1e-4 --new-lr 3e-4 --tokens-per-microbatch 16384 --grad-accum 1 --eval-same-k1

launch_job dgx4 6 r1-07-frozen-alllora-ffn \
  --freeze-backbone --core-lo 3 --core-hi 8 --k 3 --lora-all-layers --lora-rank 64 --lora-alpha 128 \
  --ffn-adapter-dim 1024 --alpha-init 0.0 \
  --ce-weight 0.0 --kd-weight 1.0 --kd-temp 1.0 --hidden-weight 0.25 --hidden-proj-warmup 150 \
  --backbone-lr 0 --new-lr 5e-4 --tokens-per-microbatch 16384 --grad-accum 1 --eval-same-k1

launch_job dgx4 7 r1-08-w8-k3-purekl-hiLR \
  --core-lo 2 --core-hi 9 --k 3 --lora-rank 64 --lora-alpha 128 --alpha-init 0.0 \
  --ce-weight 0.0 --kd-weight 1.0 --kd-temp 1.0 --hidden-weight 0.25 --hidden-proj-warmup 150 \
  --backbone-lr 2e-4 --new-lr 5e-4 --tokens-per-microbatch 16384 --grad-accum 1 --eval-same-k1

# --- dgx6 GPUs 4, 5, 6, 7 ---
launch_job dgx6 4 r1-09-w6-k3-ffn1536-hid \
  --core-lo 3 --core-hi 8 --k 3 --lora-rank 32 --lora-alpha 64 --ffn-adapter-dim 1536 --alpha-init 0.0 \
  --ce-weight 0.0 --kd-weight 1.0 --kd-temp 1.0 --hidden-weight 0.25 --hidden-proj-warmup 150 \
  --backbone-lr 2e-4 --new-lr 5e-4 --tokens-per-microbatch 16384 --grad-accum 1 --eval-same-k1

launch_job dgx6 5 r1-10-k1-purekl-hiLR-hid \
  --k 1 --lora-rank 0 \
  --ce-weight 0.0 --kd-weight 1.0 --kd-temp 1.0 --hidden-weight 0.25 --hidden-proj-warmup 150 \
  --backbone-lr 2e-4 --new-lr 5e-4 --tokens-per-microbatch 16384 --grad-accum 1

launch_job dgx6 6 r1-11-svdrt-med-5x5 \
  --init-mode svd_rrt_medium --core-lo 2 --core-hi 6 --k 5 --lora-rank 64 --lora-alpha 64 \
  --ce-weight 0.0 --kd-weight 1.0 --kd-temp 1.0 --hidden-weight 0.25 \
  --backbone-lr 1e-4 --new-lr 3e-4 --tokens-per-microbatch 8192 --grad-accum 2 --eval-step0 --eval-same-k1

launch_job dgx6 7 r1-12-svdrt-med-3x8 \
  --init-mode svd_rrt_medium --core-lo 2 --core-hi 4 --k 8 --lora-rank 32 --lora-alpha 32 \
  --ce-weight 0.0 --kd-weight 1.0 --kd-temp 1.0 --hidden-weight 0.25 \
  --backbone-lr 1e-4 --new-lr 3e-4 --tokens-per-microbatch 8192 --grad-accum 2 --eval-step0 --eval-same-k1

echo "All 12 Round 1 jobs launched!"
