"""Tile binning (port of gsplat _isect_tiles) and per-tile ordering."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .project import Projected

TILE = 16


@dataclass
class Bins:
    tiles_x: int
    tiles_y: int
    pair_tile: np.ndarray  # [P] tile id (row-major), pairs grouped by tile
    pair_gid: np.ndarray   # [P] gaussian id
    offsets: np.ndarray    # [T+1] start of each tile's pairs in pair_* arrays

    @property
    def n_tiles(self) -> int:
        return self.tiles_x * self.tiles_y

    def counts(self) -> np.ndarray:
        return np.diff(self.offsets)


def depth_key(depths: np.ndarray, key_bits: int = 32) -> np.ndarray:
    """gsplat sorts by the raw float32 bit pattern of the (positive) depth."""
    k = depths.astype(np.float32).view(np.uint32).astype(np.int64)
    return k >> (32 - key_bits)


def bin_tiles(p: Projected, width: int, height: int, key_bits: int = 32) -> Bins:
    assert width % TILE == 0 and height % TILE == 0, "image size must be a multiple of 16"
    tw, th = width // TILE, height // TILE
    ok = (p.radii > 0).all(-1)
    gid = np.nonzero(ok)[0]
    m = p.means2d[gid].astype(np.float32)
    r = p.radii[gid].astype(np.float32)
    ts = np.float32(TILE)
    tmin = np.floor(m / ts - r / ts).astype(np.int64)
    tmax = np.ceil(m / ts + r / ts).astype(np.int64)
    tmin[:, 0] = tmin[:, 0].clip(0, tw)
    tmax[:, 0] = tmax[:, 0].clip(0, tw)
    tmin[:, 1] = tmin[:, 1].clip(0, th)
    tmax[:, 1] = tmax[:, 1].clip(0, th)
    nx = tmax[:, 0] - tmin[:, 0]
    ny = tmax[:, 1] - tmin[:, 1]
    cnt = nx * ny
    keep = cnt > 0
    gid, tmin, nx, cnt = gid[keep], tmin[keep], nx[keep], cnt[keep]
    rep = np.repeat(np.arange(len(gid)), cnt)
    local = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    tx = tmin[rep, 0] + local % nx[rep]
    ty = tmin[rep, 1] + local // nx[rep]
    pair_tile = ty * tw + tx
    pair_gid = gid[rep]
    key = depth_key(p.depths[pair_gid], key_bits)
    order = np.lexsort((pair_gid, key, pair_tile))
    pair_tile, pair_gid = pair_tile[order], pair_gid[order]
    offsets = np.searchsorted(pair_tile, np.arange(tw * th + 1))
    return Bins(tw, th, pair_tile, pair_gid, offsets)


def padded_lists(b: Bins):
    """Return (tile order by descending count, [T, Lmax] pair-index matrix, counts)."""
    cnt = b.counts()
    order = np.argsort(-cnt, kind="stable")
    lmax = int(cnt.max()) if len(cnt) else 0
    mat = np.full((b.n_tiles, max(lmax, 1)), -1, np.int64)
    for row, t in enumerate(order):
        s, e = b.offsets[t], b.offsets[t + 1]
        mat[row, : e - s] = np.arange(s, e)
    return order, mat, cnt[order]


def pixel_grid():
    """Tile-local pixel (x, y) integer coordinates, row-major 16x16."""
    yy, xx = np.mgrid[0:TILE, 0:TILE]
    return xx.reshape(-1), yy.reshape(-1)


def tiles_to_image(tile_px: np.ndarray, b: Bins, tile_order: np.ndarray) -> np.ndarray:
    """tile_px: [T, 256, C] in tile_order -> image [H, W, C]."""
    T, _, C = tile_px.shape
    img = np.zeros((b.tiles_y * TILE, b.tiles_x * TILE, C), tile_px.dtype)
    for row, t in enumerate(tile_order):
        ty, tx = divmod(int(t), b.tiles_x)
        img[ty * TILE:(ty + 1) * TILE, tx * TILE:(tx + 1) * TILE] = tile_px[row].reshape(TILE, TILE, C)
    return img
