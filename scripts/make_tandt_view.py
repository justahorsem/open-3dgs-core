"""Build a camera JSON + cropped ground-truth PNG for one Tanks&Temples training view.

The INRIA 3DGS pipeline renders T&T at the stored image resolution (980x545 for
`train`) with the principal point at the image centre.  The hardware needs
multiples of 16, so the view is centre-cropped (default 976x544) and the GT
photo is cropped identically.

usage: python scripts/make_tandt_view.py DATA/tandt/train 00001.jpg OUTDIR [--width 976 --height 544 --half]
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from o3dgs.camera import Camera  # noqa: E402
from o3dgs.colmap import colmap_camera, read_cameras  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("scene_dir")
ap.add_argument("image")
ap.add_argument("outdir")
ap.add_argument("--width", type=int, default=976)
ap.add_argument("--height", type=int, default=544)
ap.add_argument("--half", action="store_true", help="downsample photo/camera by 2 first")
a = ap.parse_args()

img = Image.open(os.path.join(a.scene_dir, "images", a.image)).convert("RGB")
if a.half:
    img = img.resize((img.width // 2, img.height // 2), Image.BICUBIC)
cams = read_cameras(os.path.join(a.scene_dir, "sparse/0/cameras.bin"))
w_colmap = next(iter(cams.values()))[1]
c = colmap_camera(os.path.join(a.scene_dir, "sparse/0"), a.image, img.width / w_colmap)
ox = (img.width - a.width) // 2
oy = (img.height - a.height) // 2
cam = Camera(c.viewmat, c.fx, c.fy, img.width / 2.0 - ox, img.height / 2.0 - oy, a.width, a.height)
os.makedirs(a.outdir, exist_ok=True)
stem = f"{os.path.splitext(a.image)[0]}_{a.width}x{a.height}"
cam.save(os.path.join(a.outdir, f"cam_{stem}.json"))
gt = np.asarray(img)[oy:oy + a.height, ox:ox + a.width]
Image.fromarray(gt).save(os.path.join(a.outdir, f"gt_{stem}.png"))
print("wrote", os.path.join(a.outdir, f"cam_{stem}.json"), "and gt png")
