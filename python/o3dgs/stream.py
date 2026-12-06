"""Host -> FPGA Gaussian stream packing (256-bit beats, little endian).

Beat layout (bit ranges inclusive):
  [ 31:  0] key      float32 depth bits (RTL sorts on the top KEY_BITS)
  [ 55: 32] mx       signed, Q.MEAN_FB, mean x relative to tile origin
  [ 79: 56] my
  [ 95: 80] mA       signed conic mantissas (0.5a, b, 0.5c)
  [111: 96] mB
  [127:112] mC
  [133:128] E        shared conic exponent
  [149:134] opac     Q0.16
  [163:150] r        Q3.11
  [177:164] g
  [191:178] b
  [207:192] mask     4x4 sub-tile overlap mask
  [223:208] tile_id  row-major tile index
  [224]     seg_last   last beat of a sort segment
  [225]     tile_last  this segment closes the tile (only meaningful with seg_last)
  [226]     empty      beat carries no Gaussian (empty tile marker; seg_last=tile_last=1)

Per tile the host sends its intersecting Gaussians in ascending Gaussian id order
(i.e. unsorted by depth).  Tiles longer than SEG_CAP are cut into depth-ordered
segments of at most SEG_CAP records (coarse bucketing); the RTL radix-sorts each
segment on-chip and carries the per-pixel state across the segments of a tile.
"""
from __future__ import annotations

import numpy as np

from .fixed import FixedConfig, quantize_gaussians, quantize_pairs
from .project import Projected
from .tiles import Bins

BEAT_BYTES = 32


def _put(words: np.ndarray, lo: int, width: int, val: np.ndarray):
    """OR `val` (masked to width) into bit field [lo, lo+width) of 64-bit word array [n,4]."""
    val = val.astype(np.int64) & ((1 << width) - 1)
    val = val.astype(np.uint64)
    w, off = divmod(lo, 64)
    words[:, w] |= val << np.uint64(off)
    if off + width > 64:
        words[:, w + 1] |= val >> np.uint64(64 - off)


def build_stream(p: Projected, b: Bins, cfg: FixedConfig = FixedConfig()):
    """Returns (bytes, info).  `b` may be in any per-tile order; it is re-ordered here."""
    qg = quantize_gaussians(p, cfg)
    ktr = qg["key"]  # already truncated to cfg.key_bits by quantize_gaussians
    beats_tile, beats_pair, flags = [], [], []
    n_segments = 0
    for t in range(b.n_tiles):
        s, e = b.offsets[t], b.offsets[t + 1]
        if s == e:
            beats_tile.append(t)
            beats_pair.append(-1)
            flags.append(0b111)
            n_segments += 1
            continue
        idx = np.arange(s, e)
        g = b.pair_gid[idx]
        o = np.lexsort((g, ktr[g]))           # depth order (coarse bucketing reference)
        idx = idx[o]
        chunks = [idx[i:i + cfg.seg_cap] for i in range(0, len(idx), cfg.seg_cap)]
        for ci, ch in enumerate(chunks):
            ch = ch[np.argsort(b.pair_gid[ch], kind="stable")]   # send in id order
            n_segments += 1
            for j, pi in enumerate(ch):
                beats_tile.append(t)
                beats_pair.append(pi)
                last = j == len(ch) - 1
                flags.append((1 if last else 0) | ((2 if (last and ci == len(chunks) - 1) else 0)))
    beats_tile = np.array(beats_tile, np.int64)
    beats_pair = np.array(beats_pair, np.int64)
    flags = np.array(flags, np.int64)
    n = len(beats_tile)
    words = np.zeros((n, 4), np.uint64)
    valid = beats_pair >= 0
    bp = np.where(valid, beats_pair, 0)
    # per-pair fields need a Bins whose pair arrays are indexed by bp
    qp = quantize_pairs(p, b, cfg)
    g = b.pair_gid[bp]
    z = lambda a: np.where(valid, a, 0)
    full_key = p.depths.astype(np.float32).view(np.uint32).astype(np.int64)
    _put(words, 0, 32, z(full_key[g]))
    _put(words, 32, 24, z(qp["mx"][bp]))
    _put(words, 56, 24, z(qp["my"][bp]))
    _put(words, 80, 16, z(qg["mA"][g]))
    _put(words, 96, 16, z(qg["mB"][g]))
    _put(words, 112, 16, z(qg["mC"][g]))
    _put(words, 128, 6, z(qg["E"][g]))
    _put(words, 134, 16, z(qg["op"][g]))
    _put(words, 150, 14, z(qg["col"][g, 0]))
    _put(words, 164, 14, z(qg["col"][g, 1]))
    _put(words, 178, 14, z(qg["col"][g, 2]))
    _put(words, 192, 16, z(qp["mask"][bp]))
    _put(words, 208, 16, beats_tile)
    _put(words, 224, 3, flags)
    assert cfg.mean_w == 24 and cfg.conic_mw == 16 and cfg.color_w == 14 and cfg.p == 16, \
        "stream layout is fixed to the default FixedConfig widths"
    info = dict(beats=n, gaussian_beats=int(valid.sum()), segments=n_segments,
                tiles=b.n_tiles, tiles_x=b.tiles_x, tiles_y=b.tiles_y,
                bytes=n * BEAT_BYTES, max_tile_len=int(b.counts().max()),
                n_mean_saturated=qp["n_mean_saturated"])
    return words.astype("<u8").tobytes(), info
