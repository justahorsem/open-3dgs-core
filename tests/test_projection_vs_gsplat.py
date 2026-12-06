"""Check the NumPy projection port against gsplat's own PyTorch reference code.

Needs `torch` and `gsplat` (pip install gsplat --no-deps works on CPU because only
gsplat.cuda._torch_impl is imported).  Usage: python tests/test_projection_vs_gsplat.py [scene.ply camera.json]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import torch  # noqa: E402
from gsplat.cuda._torch_impl import (_fully_fused_projection,  # noqa: E402
                                     _quat_scale_to_covar_preci, _spherical_harmonics)

from o3dgs.camera import Camera  # noqa: E402
from o3dgs.project import project  # noqa: E402
from o3dgs.scene import load_ply  # noqa: E402


def main(ply, camj):
    sc = load_ply(ply)
    cam = Camera.load(camj)
    p = project(sc, cam)

    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    covars, _ = _quat_scale_to_covar_preci(t(sc.quats), t(sc.scales), compute_preci=False)
    radii, m2, depths, conics, _ = _fully_fused_projection(
        t(sc.means), covars, t(cam.viewmat)[None], t(cam.K)[None], cam.width, cam.height)
    campos = torch.inverse(t(cam.viewmat))[:3, 3]
    dirs = t(sc.means) - campos
    cols = torch.clamp_min(_spherical_harmonics(sc.sh_degree, dirs, t(sc.sh)) + 0.5, 0.0)
    radii, m2, depths, conics = radii[0].numpy(), m2[0].numpy(), depths[0].numpy(), conics[0].numpy()
    vis = (radii > 0).all(-1)
    vis_np = (p.radii > 0).all(-1)
    print(f"gaussians={sc.n} visible gsplat={vis.sum()} numpy={vis_np.sum()} "
          f"mismatch={(vis != vis_np).sum()}")
    both = vis & vis_np
    rel = lambda a, b: np.abs(a - b).max() / max(np.abs(b).max(), 1e-12)
    print("max |dmeans2d| px      :", np.abs(m2[both] - p.means2d[both]).max())
    print("max rel |dconic|       :", rel(p.conics[both], conics[both]))
    print("max |ddepth|           :", np.abs(depths[both] - p.depths[both]).max())
    print("radii mismatches       :", (radii[both] != p.radii[both]).any(-1).sum())
    print("max |dcolor|           :", np.abs(cols.numpy()[both] - p.colors[both]).max())


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) > 2 else ("scenes/synthetic.ply", "scenes/synthetic_cam.json")))
