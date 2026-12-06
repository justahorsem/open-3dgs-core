"""FP32 reference rasterizer.

Port of gsplat's forward kernel `RasterizeToPixels3DGSFwd.cu` (gsplat 1.5.x):
per pixel, walk the depth-sorted tile list front to back,
    sigma = 0.5*(a*dx^2 + c*dy^2) + b*dx*dy
    alpha = min(0.999, opacity * exp(-sigma));  skip if sigma < 0 or alpha < 1/255
    next_T = T * (1 - alpha);  stop (exclusive) if next_T <= 1e-4
    C += alpha * T * color;  T = next_T
Vectorised over all pixels of all tiles; loops over list position.
"""
from __future__ import annotations

import numpy as np

from .project import Projected
from .tiles import TILE, Bins, padded_lists, pixel_grid, tiles_to_image

F32 = np.float32


def render_fp32(p: Projected, b: Bins, background=None):
    order, mat, cnt = padded_lists(b)
    T_n = len(order)
    px_l, py_l = pixel_grid()
    tx = (order % b.tiles_x) * TILE
    ty = (order // b.tiles_x) * TILE
    PX = (tx[:, None] + px_l[None, :]).astype(F32) + F32(0.5)
    PY = (ty[:, None] + py_l[None, :]).astype(F32) + F32(0.5)
    T = np.ones((T_n, 256), F32)
    C = np.zeros((T_n, 256, 3), F32)
    done = np.zeros((T_n, 256), bool)
    n_steps = np.zeros((T_n, 256), np.int64)
    thr = F32(1.0 / 255.0)
    for k in range(mat.shape[1]):
        n = int((cnt > k).sum())
        if n == 0:
            break
        g = b.pair_gid[mat[:n, k]]
        mx, my = p.means2d[g, 0][:, None], p.means2d[g, 1][:, None]
        ca, cb, cc = p.conics[g, 0][:, None], p.conics[g, 1][:, None], p.conics[g, 2][:, None]
        op = p.opacities[g][:, None]
        dx = mx - PX[:n]
        dy = my - PY[:n]
        sigma = F32(0.5) * (ca * dx * dx + cc * dy * dy) + cb * dx * dy
        with np.errstate(over="ignore"):
            alpha = np.minimum(F32(0.999), op * np.exp(-sigma))
        act = ~done[:n] & ~((sigma < 0) | (alpha < thr))
        nT = T[:n] * (F32(1.0) - alpha)
        fin = act & (nT <= F32(1e-4))
        upd = act & ~fin
        done[:n] |= fin
        n_steps[:n] += upd
        vis = np.where(upd, alpha * T[:n], F32(0))
        C[:n] += vis[..., None] * p.colors[g][:, None, :]
        T[:n] = np.where(upd, nT, T[:n])
    if background is not None:
        C += T[..., None] * np.asarray(background, F32)
    img = tiles_to_image(C, b, order)
    return img, dict(alpha=1 - tiles_to_image(T[..., None], b, order)[..., 0])


def to_u8(img: np.ndarray) -> np.ndarray:
    return np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)
