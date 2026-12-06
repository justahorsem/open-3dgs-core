#!/usr/bin/env bash
# Download the real-scene test data (NOT redistributed with this repository):
#   * pretrained 3DGS model of Tanks&Temples "train" (7000 iterations, official 3DGS training),
#     mirrored on Hugging Face by Voxel51 (dataset Voxel51/gaussian_splatting)
#   * the T&T "train" photos + COLMAP cameras from the INRIA 3DGS release (tandt_db.zip, ~650 MB)
# and build the camera/ground-truth views used in docs/results.md.
# Check the licences of both sources before using the data.
#
# usage: scripts/fetch_tandt_train.sh [DATA_DIR=data]
set -euo pipefail
D=${1:-data}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$D/views"
if [ ! -f "$D/train_7000.ply" ]; then
  curl -L -o "$D/train_7000.ply" \
    "https://huggingface.co/datasets/Voxel51/gaussian_splatting/resolve/main/FO_dataset/train/point_cloud/iteration_7000/point_cloud.ply"
fi
if [ ! -d "$D/tandt/train" ]; then
  curl -L -o "$D/tandt_db.zip" "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip"
  (cd "$D" && unzip -q tandt_db.zip "tandt/train/*" && rm tandt_db.zip)
fi
for im in 00001 00081 00161; do
  python3 "$ROOT/scripts/make_tandt_view.py" "$D/tandt/train" "$im.jpg" "$D/views"
  python3 "$ROOT/scripts/make_tandt_view.py" "$D/tandt/train" "$im.jpg" "$D/views" --half --width 480 --height 272
done
python3 "$ROOT/scripts/make_novel_view.py" "$D/views/cam_novel_640x480.json"
echo
echo "example:"
echo "  make render_real PLY=$D/train_7000.ply CAM=$D/views/cam_00001_976x544.json GT=$D/views/gt_00001_976x544.png"
