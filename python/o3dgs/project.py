"""Host-side preprocessing: 3D -> 2D EWA projection and SH colour evaluation.

This is a float32 NumPy port of gsplat's reference PyTorch implementation
(gsplat/cuda/_torch_impl.py: _quat_scale_to_covar_preci, _world_to_cam,
_persp_proj, _fully_fused_projection, _eval_sh_bases_fast) with the default
settings of gsplat.rasterization(): eps2d=0.3, near=0.01, no antialiasing,
packed=False.  `tests/test_projection_vs_gsplat.py` checks it against gsplat itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import Camera
from .scene import Scene

F32 = np.float32


@dataclass
class Projected:
    means2d: np.ndarray  # [N,2] float32 pixel coords
    conics: np.ndarray   # [N,3] float32 (a, b, c): sigma = .5(a dx^2 + c dy^2) + b dx dy
    depths: np.ndarray   # [N]   float32 camera-space z
    radii: np.ndarray    # [N,2] int32 (0 = culled)
    colors: np.ndarray   # [N,3] float32, >= 0 (may exceed 1)
    opacities: np.ndarray  # [N] float32


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-12)
    w, x, y, z = [q[:, i] for i in range(4)]
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return R.reshape(-1, 3, 3).astype(F32)


def eval_sh_bases(basis_dim: int, d: np.ndarray) -> np.ndarray:
    r = np.empty(d.shape[:-1] + (basis_dim,), F32)
    r[..., 0] = 0.2820947917738781
    if basis_dim <= 1:
        return r
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    A = -0.48860251190292
    r[..., 2] = -A * z
    r[..., 3] = A * x
    r[..., 1] = A * y
    if basis_dim <= 4:
        return r
    z2 = z * z
    B = -1.092548430592079 * z
    A = 0.5462742152960395
    C1 = x * x - y * y
    S1 = 2 * x * y
    r[..., 6] = 0.9461746957575601 * z2 - 0.3153915652525201
    r[..., 7] = B * x
    r[..., 5] = B * y
    r[..., 8] = A * C1
    r[..., 4] = A * S1
    if basis_dim <= 9:
        return r
    C = -2.285228997322329 * z2 + 0.4570457994644658
    B = 1.445305721320277 * z
    A = -0.5900435899266435
    C2 = x * C1 - y * S1
    S2 = x * S1 + y * C1
    r[..., 12] = z * (1.865881662950577 * z2 - 1.119528997770346)
    r[..., 13] = C * x
    r[..., 11] = C * y
    r[..., 14] = B * C1
    r[..., 10] = B * S1
    r[..., 15] = A * C2
    r[..., 9] = A * S2
    if basis_dim <= 16:
        return r
    raise ValueError("SH degree > 3 not supported")


def project(scene: Scene, cam: Camera, eps2d: float = 0.3, near: float = 0.01,
            far: float = 1e10) -> Projected:
    R = quat_to_rotmat(scene.quats)
    M = (R * scene.scales[:, None, :]).astype(F32)
    cov3 = np.einsum("nij,nkj->nik", M, M).astype(F32)

    Rv = cam.viewmat[:3, :3].astype(F32)
    tv = cam.viewmat[:3, 3].astype(F32)
    mc = (np.einsum("ij,nj->ni", Rv, scene.means) + tv).astype(F32)
    covc = np.einsum("ij,njk,lk->nil", Rv, cov3, Rv).astype(F32)

    tx, ty, tz = mc[:, 0], mc[:, 1], mc[:, 2]
    fx, fy, cx, cy = F32(cam.fx), F32(cam.fy), F32(cam.cx), F32(cam.cy)
    W, H = cam.width, cam.height
    with np.errstate(divide="ignore", invalid="ignore"):
        tz2 = tz * tz
        tan_fovx = F32(0.5) * W / fx
        tan_fovy = F32(0.5) * H / fy
        lim_x_pos = (W - cx) / fx + F32(0.3) * tan_fovx
        lim_x_neg = cx / fx + F32(0.3) * tan_fovx
        lim_y_pos = (H - cy) / fy + F32(0.3) * tan_fovy
        lim_y_neg = cy / fy + F32(0.3) * tan_fovy
        txc = tz * np.clip(tx / tz, -lim_x_neg, lim_x_pos)
        tyc = tz * np.clip(ty / tz, -lim_y_neg, lim_y_pos)
        O = np.zeros_like(tz)
        J = np.stack([fx / tz, O, -fx * txc / tz2, O, fy / tz, -fy * tyc / tz2], -1).reshape(-1, 2, 3)
        cov2 = np.einsum("nij,njk,nlk->nil", J, covc, J).astype(F32)
        m2 = np.stack([fx * tx + cx * tz, fy * ty + cy * tz], -1) / tz[:, None]
        m2 = m2.astype(F32)

        cov2 = cov2 + np.eye(2, dtype=F32) * F32(eps2d)
        det = cov2[:, 0, 0] * cov2[:, 1, 1] - cov2[:, 0, 1] * cov2[:, 1, 0]
        det = np.maximum(det, F32(1e-10))
        conics = np.stack([cov2[:, 1, 1] / det,
                           -(cov2[:, 0, 1] + cov2[:, 1, 0]) / F32(2.0) / det,
                           cov2[:, 0, 0] / det], -1).astype(F32)
        rx = np.ceil(F32(3.33) * np.sqrt(cov2[:, 0, 0]))
        ry = np.ceil(F32(3.33) * np.sqrt(cov2[:, 1, 1]))
    radius = np.stack([rx, ry], -1)
    valid = (det > 0) & (tz > near) & (tz < far)
    radius[~valid] = 0
    inside = ((m2[:, 0] + radius[:, 0] > 0) & (m2[:, 0] - radius[:, 0] < W)
              & (m2[:, 1] + radius[:, 1] > 0) & (m2[:, 1] - radius[:, 1] < H))
    radius[~inside] = 0
    radius = np.nan_to_num(radius, nan=0.0, posinf=0.0, neginf=0.0)
    radii = radius.astype(np.int32)

    # view-dependent colour (gsplat.rasterization with sh_degree set)
    dirs = scene.means - cam.campos[None, :]
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True).clip(min=1e-12)
    bases = eval_sh_bases(scene.sh.shape[1], dirs.astype(F32))
    colors = (bases[..., None] * scene.sh).sum(1).astype(F32)
    colors = np.maximum(colors + F32(0.5), F32(0.0))
    return Projected(m2, np.nan_to_num(conics), tz.astype(F32), radii, colors,
                     scene.opacities.astype(F32))
