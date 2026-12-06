"""Camera JSON + ground-truth PNG for a NeRF-Synthetic (Blender) test frame.

Blender cameras are OpenGL style (x right, y up, z backwards); they are converted
to the OpenCV convention used here.  The RGBA ground truth is composited on a
white background, as in the standard 3DGS / NeRF evaluation.  800x800 is already a
multiple of 16; --size resamples camera and photo (e.g. 256 for M1's 256x256).

usage: python scripts/make_blender_view.py DATA/nerf_synthetic/lego 0 OUTDIR [--size 800]
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from o3dgs.camera import Camera  # noqa: E402


def blender_camera(transforms: dict, frame: int, size: int) -> Camera:
    c2w = np.array(transforms["frames"][frame]["transform_matrix"], np.float64)
    c2w[:3, 1:3] *= -1  # OpenGL -> OpenCV
    f = 0.5 * size / np.tan(0.5 * transforms["camera_angle_x"])
    return Camera(np.linalg.inv(c2w).astype(np.float32), f, f, size / 2.0, size / 2.0, size, size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_dir")
    ap.add_argument("frame", type=int)
    ap.add_argument("outdir")
    ap.add_argument("--size", type=int, default=800)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    assert a.size % 16 == 0
    tr = json.load(open(os.path.join(a.scene_dir, f"transforms_{a.split}.json")))
    cam = blender_camera(tr, a.frame, a.size)
    rel = tr["frames"][a.frame]["file_path"]
    img = Image.open(os.path.join(a.scene_dir, rel + ".png")).convert("RGBA")
    if img.size != (a.size, a.size):
        img = img.resize((a.size, a.size), Image.LANCZOS)
    rgba = np.asarray(img).astype(np.float64) / 255.0
    rgb = rgba[..., :3] * rgba[..., 3:] + (1.0 - rgba[..., 3:])
    scene = os.path.basename(os.path.normpath(a.scene_dir))
    stem = f"{scene}_{a.split}{a.frame:03d}_{a.size}"
    os.makedirs(a.outdir, exist_ok=True)
    cam.save(os.path.join(a.outdir, f"cam_{stem}.json"))
    Image.fromarray(np.round(rgb * 255).astype(np.uint8)).save(os.path.join(a.outdir, f"gt_{stem}.png"))
    print("wrote", os.path.join(a.outdir, f"cam_{stem}.json"), "and gt png")


if __name__ == "__main__":
    main()
