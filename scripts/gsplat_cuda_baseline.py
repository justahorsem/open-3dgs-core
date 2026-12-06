"""Float baseline with the real gsplat CUDA rasterizer (run on a machine with an NVIDIA GPU).

Renders a view with gsplat.rasterization() using the settings this project models
(eps2d=0.3, near=0.01, classic mode, no background, SH from the .ply) and compares:
  * gsplat CUDA      vs  our FP32 port (out/<run>/ref_fp32.png)
  * gsplat CUDA      vs  RTL output   (out/<run>/rtl.png)       -> the true M1/M2 "vs FP32 gsplat" numbers
  * gsplat CUDA, RTL vs  ground truth (if --gt)                  -> dPSNR

usage:
  pip install torch gsplat numpy pillow
  python scripts/gsplat_cuda_baseline.py --ply data/train_7000.ply \
      --cam data/views/cam_00001_976x544.json --run out/train_00001_976x544 \
      [--gt data/views/gt_00001_976x544.png]
Writes <run>/gsplat_cuda.png and <run>/gsplat_cuda_report.json.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from o3dgs.camera import Camera  # noqa: E402
from o3dgs.metrics import compare  # noqa: E402
from o3dgs.scene import load_ply  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--cam", required=True)
    ap.add_argument("--run", required=True, help="output dir of `make render_real` for this view")
    ap.add_argument("--gt", default=None)
    ap.add_argument("--bg", default="", help="background RGB, e.g. 1,1,1 (default black)")
    a = ap.parse_args()

    import torch
    import gsplat
    from gsplat import rasterization
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    dev = "cuda"
    sc = load_ply(a.ply)
    cam = Camera.load(a.cam)
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)
    with torch.no_grad():
        img, alpha, meta = rasterization(
            t(sc.means), t(sc.quats), t(sc.scales), t(sc.opacities), t(sc.sh),
            t(cam.viewmat)[None], t(cam.K)[None], cam.width, cam.height,
            near_plane=0.01, far_plane=1e10, eps2d=0.3, sh_degree=sc.sh_degree,
            packed=False, tile_size=16, rasterize_mode="classic", render_mode="RGB",
            backgrounds=(torch.tensor([[float(x) for x in a.bg.split(",")]], device=dev) if a.bg else None))
    cuda = np.round(img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    os.makedirs(a.run, exist_ok=True)
    Image.fromarray(cuda).save(os.path.join(a.run, "gsplat_cuda.png"))

    rep = dict(view=os.path.basename(a.cam), gsplat_version=gsplat.__version__,
               torch_version=torch.__version__, gpu=torch.cuda.get_device_name(0), background=a.bg or "0,0,0")
    ld = lambda n: np.asarray(Image.open(os.path.join(a.run, n)).convert("RGB"))
    if os.path.exists(os.path.join(a.run, "ref_fp32.png")):
        rep["fp32_port_vs_gsplat_cuda"] = compare(ld("ref_fp32.png"), cuda)
    # rtl.png if the Verilator run exists here, else golden.png (bit-identical to the RTL)
    hw = "rtl.png" if os.path.exists(os.path.join(a.run, "rtl.png")) else "golden.png"
    rep["hw_image"] = hw
    if os.path.exists(os.path.join(a.run, hw)):
        rep["rtl_vs_gsplat_cuda"] = compare(ld(hw), cuda)
    if a.gt:
        gt = np.asarray(Image.open(a.gt).convert("RGB"))
        rep["gsplat_cuda_vs_gt"] = compare(cuda, gt)
        if "rtl_vs_gsplat_cuda" in rep:
            rep["rtl_vs_gt"] = compare(ld(hw), gt)
            rep["delta_psnr_vs_gt_db"] = rep["gsplat_cuda_vs_gt"]["psnr"] - rep["rtl_vs_gt"]["psnr"]
    with open(os.path.join(a.run, "gsplat_cuda_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
