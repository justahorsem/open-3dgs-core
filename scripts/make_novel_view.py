"""Novel orbit camera around the Tanks&Temples `train` locomotive (used for the 640x480 runs).

The scene up axis and centre were estimated from the point cloud (PCA of opaque
Gaussians); the camera orbits at radius 6 at azimuth 320 degrees.

usage: python scripts/make_novel_view.py OUT.json [--width 640 --height 480 --azimuth 320]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from o3dgs.camera import look_at  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--azimuth", type=float, default=320.0)
ap.add_argument("--radius", type=float, default=6.0)
a = ap.parse_args()
up = np.array([-0.119, -0.928, 0.354])
a1 = np.array([0.939, 0.011, 0.345])
a2 = np.cross(up, a1)
ctr = np.array([-0.08, -0.01, 0.23])
t = np.deg2rad(a.azimuth)
eye = ctr + a.radius * (np.cos(t) * a1 + np.sin(t) * a2) + 1.0 * up
look_at(eye, ctr, up, a.width, a.height, 60).save(a.out)
print("wrote", a.out)
