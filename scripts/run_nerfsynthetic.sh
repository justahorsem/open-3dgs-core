#!/usr/bin/env bash
# M1 on NeRF-Synthetic Lego / Chair (Linux + NVIDIA GPU; no Verilator needed):
#   download scene -> train 3DGS with gsplat (30k steps, white background) -> export .ply
#   -> for test views 0/96/192 at 800x800: FP32 port + fixed-point golden (== RTL bit for bit)
#   -> real gsplat CUDA render (white background) -> metrics vs gsplat and vs ground truth.
# Results: out/nerfsynthetic_summary.txt, data/<scene>_gsplat_30k.{ply,json}
# usage: bash scripts/run_nerfsynthetic.sh [scenes="lego chair"] [steps=30000]
# Data: 100 train + every 8th test image (25, the usual 3DGS/Mip-NeRF subsampling), fetched as
# byte ranges of the packed nerf_synthetic.zip (~50 MB per scene);
# per-file mirror downloads (slow, rate limited) are the fallback.
set -euo pipefail
cd "$(dirname "$0")/.."
SCENES=${1:-"lego chair"}
STEPS=${2:-30000}
HF="https://huggingface.co/datasets/pablovela5620/nerf-synthetic-mirror/resolve/main"
ZIP="https://huggingface.co/datasets/XayahHina/nerf_synthetic/resolve/main/nerf_synthetic.zip"
export PYTHONPATH=$PWD/python
python3 -c "import torch, gsplat; assert torch.cuda.is_available(); print('gsplat', gsplat.__version__, torch.cuda.get_device_name(0))" \
  || { echo "need: pip install torch gsplat numpy pillow  (CUDA GPU required)"; exit 1; }
mkdir -p data/nerf_synthetic data/views out
SUM=out/nerfsynthetic_summary.txt
: > "$SUM"
for s in $SCENES; do
  D=data/nerf_synthetic/$s
  if [ ! -f "$D/.complete" ]; then
    echo "[data] fetching $s from the packed NeRF-Synthetic zip (range requests)"
    TEST=$(for i in $(seq 0 8 199); do printf '%s/test/r_%d.png ' "$s" "$i"; done)
    python3 scripts/fetch_zip_members.py "$ZIP" data/nerf_synthetic "$s/transforms_*" "$s/train/r_*" $TEST || {
      echo "[data] zip fetch failed, falling back to per-file downloads"
      mkdir -p "$D/train" "$D/test"
      for sp in train test; do curl -sfL -o "$D/transforms_$sp.json" "$HF/$s/transforms_$sp.json"; done
      { for i in $(seq 0 99); do echo "train/r_$i.png"; done; for i in $(seq 0 8 199); do echo "test/r_$i.png"; done; } \
        | xargs -P 32 -I{} sh -c '[ -s "$1/$2" ] || curl -sfL --retry 3 -o "$1/$2" "$3/$2"' _ "$D" {} "$HF/$s"
    }
    n=$(ls "$D/train" "$D/test" | grep -cE '^r_[0-9]+\.png$'); [ "$n" -eq 125 ] || { echo "download incomplete: $n/125"; exit 1; }
    touch "$D/.complete"
  fi
  PLY=data/${s}_gsplat_${STEPS}.ply
  if [ ! -f "$PLY" ]; then
    python3 scripts/train_blender_gsplat.py --scene "$D" --out "$PLY" --steps "$STEPS" --eval-every 8 | tee "out/train_${s}.log"
  fi
  echo "== $s training: $(cat "${PLY%.ply}.json" | tr -d '\n' | tr -s ' ')" | tee -a "$SUM"
  for f in 0 96 192; do
    python3 scripts/make_blender_view.py "$D" "$f" data/views > /dev/null
    v=$(printf "%s_test%03d_800" "$s" "$f")
    python3 -m o3dgs.cli prep --ply "$PLY" --cam "data/views/cam_$v.json" --outdir "out/$v" --bg 1,1,1
    python3 scripts/gsplat_cuda_baseline.py --ply "$PLY" --cam "data/views/cam_$v.json" --run "out/$v" \
      --gt "data/views/gt_$v.png" --bg 1,1,1 | tee -a "$SUM"
  done
done
echo "summary: $SUM"
