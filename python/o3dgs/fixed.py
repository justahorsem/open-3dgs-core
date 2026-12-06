"""Bit-accurate fixed-point golden model of the open-3dgs-core datapath.

Everything here is integer arithmetic that the RTL reproduces bit for bit.
`FixedConfig()` defaults are the formats implemented in rtl/; other values are
only used for the bit-width sweep (scripts/sweep_bitwidths.py).

Per (Gaussian, tile) record, produced by the host:
  key      : top KEY_BITS of the float32 depth bit pattern (sort key)
  mx, my   : mean relative to the tile origin, signed Q(MEAN_W-MEAN_FB).MEAN_FB, saturated
  mA,mB,mC : conic (0.5a, b, 0.5c) as signed CONIC_MW-bit mantissas sharing exponent E
             sigma = (mA dx^2 + mB dx dy + mC dy^2) * 2^-(E + 2*MEAN_FB)
  E        : 6-bit shared exponent, 0..47
  opac     : unsigned Q0.P
  r, g, b  : unsigned Q(COLOR_W-COLOR_FB).COLOR_FB, saturated
  mask     : 16-bit sub-tile (4x4) overlap mask from the gsplat 3.33-sigma box
Per pixel (hardware PE):
  sigma_fx = round(q >> (E + 2*MEAN_FB - SIGMA_FB));  skip if q < 0 or sigma_fx >= 8.0
  t = sigma*log2(e);  exp(-sigma) = 2^-frac(t) (LUT + linear interp) >> int(t)
  alpha = min(round(opac*e), ALPHA_MAX);  skip if 255*alpha < 2^P
  nT = round(T*(2^P - alpha));  pixel done (exclusive) if nT <= T_EPS
  acc += round(alpha*T) * color;  T = nT
Per pixel at the end: acc += T * bg (background register, Q.COLOR_FB), out = round(255*acc) clamped.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .project import Projected
from .tiles import TILE, Bins, padded_lists, pixel_grid, tiles_to_image


E_MAX = 47


@dataclass(frozen=True)
class FixedConfig:
    key_bits: int = 24
    mean_w: int = 24
    mean_fb: int = 8
    conic_mw: int = 16
    sigma_fb: int = 12
    lut_bits: int = 8          # 2^lut_bits-entry exp2 LUT (+1 guard entry), linear interp
    p: int = 16                # fraction bits of opacity / exp / alpha / transmittance
    color_w: int = 14
    color_fb: int = 11
    tskip: int = 0             # relaxed sub-tile skip: freeze when all T < tskip (Q0.P); 0 = exact
    cull: bool = True          # sub-tile bounding-box culling
    seg_cap: int = 2048        # max records per sorted segment (on-chip buffer depth)

    @property
    def alpha_max(self) -> int:
        return int(math.floor(0.999 * (1 << self.p)))

    @property
    def t_eps(self) -> int:
        return int(math.floor(1e-4 * (1 << self.p)))

    @property
    def sigma_max(self) -> int:
        return 8 << self.sigma_fb

    @property
    def log2e(self) -> int:
        return int(round(math.log2(math.e) * (1 << 15)))

    def exp_lut(self) -> np.ndarray:
        n = 1 << self.lut_bits
        i = np.arange(n + 1, dtype=np.float64)
        return np.round((1 << self.p) * np.exp2(-i / n)).astype(np.int64)


# --------------------------------------------------------------------------- quantisation
def quantize_gaussians(p: Projected, cfg: FixedConfig):
    """Per-Gaussian fixed-point fields (tile independent)."""
    c = p.conics.astype(np.float64)
    A, B, C = 0.5 * c[:, 0], c[:, 1], 0.5 * c[:, 2]
    mx = np.maximum(np.maximum(np.abs(A), np.abs(B)), np.abs(C))
    lim = (1 << (cfg.conic_mw - 1)) - 1
    with np.errstate(divide="ignore"):
        E = np.floor(np.log2(lim / np.where(mx > 0, mx, 1e-300)))
    E = np.clip(E, 0, E_MAX).astype(np.int64)   # E_MAX keeps every shift < 64 bits
    E[mx == 0] = E_MAX
    sc = np.exp2(E.astype(np.float64))
    q = lambda v: np.clip(np.round(v * sc), -lim, lim).astype(np.int64)
    mA, mB, mC = q(A), q(B), q(C)
    op = np.clip(np.round(p.opacities.astype(np.float64) * (1 << cfg.p)), 0, (1 << cfg.p) - 1).astype(np.int64)
    cmax = (1 << cfg.color_w) - 1
    col = np.clip(np.round(p.colors.astype(np.float64) * (1 << cfg.color_fb)), 0, cmax).astype(np.int64)
    key = p.depths.astype(np.float32).view(np.uint32).astype(np.int64) >> (32 - cfg.key_bits)
    return dict(mA=mA, mB=mB, mC=mC, E=E, op=op, col=col, key=key)


def quantize_pairs(p: Projected, b: Bins, cfg: FixedConfig):
    """Per (Gaussian, tile) fields: tile-relative mean and sub-tile mask."""
    g = b.pair_gid
    tx = (b.pair_tile % b.tiles_x) * TILE
    ty = (b.pair_tile // b.tiles_x) * TILE
    m = p.means2d[g].astype(np.float64)
    lim = (1 << (cfg.mean_w - 1)) - 1
    rx = m[:, 0] - tx
    ry = m[:, 1] - ty
    mx = np.clip(np.round(rx * (1 << cfg.mean_fb)), -lim - 1, lim).astype(np.int64)
    my = np.clip(np.round(ry * (1 << cfg.mean_fb)), -lim - 1, lim).astype(np.int64)
    sat = (np.abs(rx * (1 << cfg.mean_fb)) > lim) | (np.abs(ry * (1 << cfg.mean_fb)) > lim)
    # sub-tile mask: pixel centres i+0.5 inside [m - r, m + r]
    r = p.radii[g].astype(np.float64)
    x0 = np.clip(np.ceil(rx - r[:, 0] - 0.5), 0, 16).astype(np.int64)
    x1 = np.clip(np.floor(rx + r[:, 0] - 0.5), -1, 15).astype(np.int64)
    y0 = np.clip(np.ceil(ry - r[:, 1] - 0.5), 0, 16).astype(np.int64)
    y1 = np.clip(np.floor(ry + r[:, 1] - 0.5), -1, 15).astype(np.int64)
    if cfg.cull:
        sx0, sx1, sy0, sy1 = x0 // 4, x1 // 4, y0 // 4, y1 // 4
        ok = (x1 >= x0) & (y1 >= y0)
        mask = np.zeros(len(g), np.int64)
        for s in range(16):
            sy, sx = divmod(s, 4)
            hit = ok & (sx >= sx0) & (sx <= sx1) & (sy >= sy0) & (sy <= sy1)
            mask |= hit.astype(np.int64) << s
    else:
        mask = np.full(len(g), 0xFFFF, np.int64)
    return dict(mx=mx, my=my, mask=mask, n_mean_saturated=int(sat.sum()))


def golden_order(b: Bins, qg, cfg: FixedConfig) -> Bins:
    """Order inside each tile = stable sort by truncated key of id-ordered input
    (exactly what the segmented hardware radix sorter produces)."""
    key = qg["key"][b.pair_gid]
    o = np.lexsort((b.pair_gid, key, b.pair_tile))
    return Bins(b.tiles_x, b.tiles_y, b.pair_tile[o], b.pair_gid[o], b.offsets.copy())


# --------------------------------------------------------------------------- pixel math
def rshift_round(v: np.ndarray, sh: np.ndarray) -> np.ndarray:
    """Arithmetic right shift with round-half-up; sh >= 1."""
    return (v + (np.int64(1) << (sh - 1))) >> sh


def exp_neg(sigma_fx: np.ndarray, cfg: FixedConfig, lut: np.ndarray) -> np.ndarray:
    """2^P * exp(-sigma), sigma in Q.SIGMA_FB, 0 <= sigma < 8."""
    t = (sigma_fx * cfg.log2e + (1 << 14)) >> 15
    k = t >> cfg.sigma_fb
    f = t & ((1 << cfg.sigma_fb) - 1)
    rb = cfg.sigma_fb - cfg.lut_bits
    idx = f >> rb
    if rb > 0:
        r = f & ((1 << rb) - 1)
        e = (lut[idx] * ((1 << rb) - r) + lut[idx + 1] * r + (1 << (rb - 1))) >> rb
    else:
        e = lut[idx]
    return e >> k


def bg_fixed(background, cfg: FixedConfig = FixedConfig()) -> np.ndarray:
    """Background colour as the hardware register value (unsigned Q.COLOR_FB per channel)."""
    if background is None:
        return np.zeros(3, np.int64)
    cmax = (1 << cfg.color_w) - 1
    return np.clip(np.round(np.asarray(background, np.float64) * (1 << cfg.color_fb)), 0, cmax).astype(np.int64)


def render_golden(p: Projected, b: Bins, cfg: FixedConfig = FixedConfig(), stats: bool = True,
                  background=None):
    qg = quantize_gaussians(p, cfg)
    bo = golden_order(b, qg, cfg)
    qp = quantize_pairs(p, bo, cfg)
    lut = cfg.exp_lut()
    order, mat, cnt = padded_lists(bo)
    Tn = len(order)
    px_l, py_l = pixel_grid()
    one = np.int64(1) << cfg.p
    half = np.int64(1) << (cfg.p - 1)
    PXq = ((2 * px_l + 1) << (cfg.mean_fb - 1)).astype(np.int64)[None, :]
    PYq = ((2 * py_l + 1) << (cfg.mean_fb - 1)).astype(np.int64)[None, :]
    sub = ((py_l // 4) * 4 + px_l // 4).astype(np.int64)  # pixel -> sub-tile
    T = np.full((Tn, 256), one, np.int64)
    acc = np.zeros((Tn, 256, 3), np.int64)
    done = np.zeros((Tn, 256), bool)
    frozen = np.zeros((Tn, 16), bool)
    st = dict(pairs=0, subpairs_total=0, subpairs_culled=0, subpairs_frozen=0,
              subpairs_eval=0, blends=0)
    for k in range(mat.shape[1]):
        n = int((cnt > k).sum())
        if n == 0:
            break
        pi = mat[:n, k]
        g = bo.pair_gid[pi]
        mask = qp["mask"][pi]
        # sub-tile freeze state (before this Gaussian)
        if cfg.tskip > 0:
            low = done[:n] | (T[:n] < cfg.tskip)
        else:
            low = done[:n]
        frozen[:n] = _subtile_all(low)
        inmask = ((mask[:, None] >> np.arange(16)[None, :]) & 1).astype(bool)
        live_sub = inmask & ~frozen[:n]
        if stats:
            st["pairs"] += n
            st["subpairs_total"] += 16 * n
            st["subpairs_culled"] += int((~inmask).sum())
            st["subpairs_frozen"] += int((inmask & frozen[:n]).sum())
            st["subpairs_eval"] += int(live_sub.sum())
        live = live_sub[:, sub] & ~done[:n]
        dx = PXq - qp["mx"][pi][:, None]
        dy = PYq - qp["my"][pi][:, None]
        q = (qg["mA"][g][:, None] * dx * dx + qg["mB"][g][:, None] * dx * dy
             + qg["mC"][g][:, None] * dy * dy)
        sh = (qg["E"][g] + 2 * cfg.mean_fb - cfg.sigma_fb)[:, None]
        sigma = rshift_round(q, sh)
        ok = live & (q >= 0) & (sigma < cfg.sigma_max)
        sigma = np.where(ok, sigma, 0)
        e = exp_neg(sigma, cfg, lut)
        alpha = np.minimum((qg["op"][g][:, None] * e + half) >> cfg.p, cfg.alpha_max)
        ok &= alpha * 255 >= one
        nT = (T[:n] * (one - alpha) + half) >> cfg.p
        fin = ok & (nT <= cfg.t_eps)
        upd = ok & ~fin
        done[:n] |= fin
        vis = np.where(upd, (alpha * T[:n] + half) >> cfg.p, 0)
        acc[:n] += vis[..., None] * qg["col"][g][:, None, :]
        T[:n] = np.where(upd, nT, T[:n])
        if stats:
            st["blends"] += int(upd.sum())
    # background: acc += T_final * bg  (T in Q0.P, bg in Q.COLOR_FB -> same Q as acc)
    acc = acc + T[..., None] * bg_fixed(background, cfg)[None, None, :]
    sh_out = cfg.p + cfg.color_fb
    out = np.clip((acc * 255 + (np.int64(1) << (sh_out - 1))) >> sh_out, 0, 255).astype(np.uint8)
    img = tiles_to_image(out, bo, order)
    st["n_mean_saturated"] = qp["n_mean_saturated"]
    return img, st


def _subtile_all(flags: np.ndarray) -> np.ndarray:
    """[n,256] pixel flags (row-major 16x16) -> [n,16] all-true per 4x4 sub-tile."""
    n = flags.shape[0]
    f = flags.reshape(n, 4, 4, 4, 4)  # (sy, py, sx, px)
    return f.transpose(0, 1, 3, 2, 4).reshape(n, 16, 16).all(-1)
