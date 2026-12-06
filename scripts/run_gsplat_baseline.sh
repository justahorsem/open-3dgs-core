#!/usr/bin/env bash
# One-shot float baseline on a Linux + NVIDIA GPU machine (no Verilator needed):
#   download T&T train data -> host prep (FP32 port + golden model, golden == RTL bit for bit)
#   -> real gsplat CUDA render -> metrics.  Results: out/gsplat_baseline_summary.txt
# usage: bash scripts/run_gsplat_baseline.sh   (from the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -c "import torch, gsplat; assert torch.cuda.is_available(); print('gsplat', gsplat.__version__, torch.cuda.get_device_name(0))" \
  || { echo "need: pip install torch gsplat numpy pillow  (CUDA GPU required)"; exit 1; }
bash scripts/fetch_tandt_train.sh data
export PYTHONPATH=$PWD/python
: > out_summary.tmp
for v in 00001_976x544 00081_976x544 00161_976x544 novel_640x480; do
  gt=data/views/gt_${v}.png; [ -f "$gt" ] || gt=""
  python3 -m o3dgs.cli prep --ply data/train_7000.ply --cam data/views/cam_${v}.json --outdir out/train_${v}
  python3 scripts/gsplat_cuda_baseline.py --ply data/train_7000.ply --cam data/views/cam_${v}.json \
    --run out/train_${v} ${gt:+--gt $gt} | tee -a out_summary.tmp
done
mkdir -p out && mv out_summary.tmp out/gsplat_baseline_summary.txt
echo "summary: out/gsplat_baseline_summary.txt"
