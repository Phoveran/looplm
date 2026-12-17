#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
project_root=$PWD
archive=assets/checkpoints/progen2-small.tar.gz
python="$project_root/.envs/progen-loop-v01/bin/python"
upstream=vendor/progen/progen2
mkdir -p runs/baseline "$upstream/checkpoints/progen2-small"

printf '%s  %s\n' a36f592790680d7fd7c5cc797d3b8118 "$archive" | md5sum -c -
sha256sum "$archive" "$upstream/tokenizer.json" > runs/baseline/assets.sha256
git -C vendor/progen rev-parse HEAD > runs/baseline/upstream-commit.txt
tar -xzf "$archive" -C "$upstream/checkpoints/progen2-small"
"$python" -m pip freeze --all > runs/baseline/pip-freeze.txt

"$python" - <<'PY' | tee runs/baseline/gpu.txt
import torch

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access a CUDA GPU")
print("PyTorch", torch.__version__)
print("CUDA", torch.version.cuda)
print("GPU", torch.cuda.get_device_name())
print("BF16 supported", torch.cuda.is_bf16_supported())
if not torch.cuda.is_bf16_supported():
    raise SystemExit("Selected GPU does not support BF16")
PY

cd "$upstream"
"$python" likelihood.py --model progen2-small --fp16 false --sanity true 2>&1 | tee "$project_root/runs/baseline/official-likelihood.log"
