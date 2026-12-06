"""Exhaustive error analysis of the hardware exp(-sigma) unit.

Evaluates every representable sigma (Q4.12, 0 <= sigma < 8) through the
bit-exact golden implementation and compares with float64 exp(-sigma_fx/4096).
Also reports the end-to-end alpha error for opacity = 1 (worst case).

usage: python scripts/exp_error.py [--lut-bits 8] [--out docs/exp_error.md]
"""
import argparse
import dataclasses
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from o3dgs.fixed import FixedConfig, exp_neg  # noqa: E402


def analyse(cfg):
    lut = cfg.exp_lut()
    sig = np.arange(cfg.sigma_max, dtype=np.int64)
    hw = exp_neg(sig, cfg, lut).astype(np.float64)
    ref = np.exp(-sig / (1 << cfg.sigma_fb)) * (1 << cfg.p)
    err = hw - ref
    rel = err / ref
    op = (1 << cfg.p) - 1
    a_hw = np.minimum((op * hw.astype(np.int64) + (1 << (cfg.p - 1))) >> cfg.p, cfg.alpha_max)
    a_ref = np.minimum(op / (1 << cfg.p) * np.exp(-sig / (1 << cfg.sigma_fb)), 0.999) * (1 << cfg.p)
    # LUT + linear interpolation alone: every fraction f of t (k = 0)
    f = np.arange(1 << cfg.sigma_fb, dtype=np.int64)
    rb = cfg.sigma_fb - cfg.lut_bits
    idx, r = f >> rb, f & ((1 << rb) - 1)
    e = (lut[idx] * ((1 << rb) - r) + lut[idx + 1] * r + ((1 << (rb - 1)) if rb else 0)) >> rb if rb else lut[idx]
    lut_err = np.abs(e - np.exp2(-f / (1 << cfg.sigma_fb)) * (1 << cfg.p)).max()
    return dict(lut_interp_max_lsb=float(lut_err), max_abs_lsb=float(np.abs(err).max()), mean_abs_lsb=float(np.abs(err).mean()),
                max_rel=float(np.abs(rel).max()),
                max_rel_above_thr=float(np.abs(rel[ref >= (1 << cfg.p) / 255]).max()),
                alpha_max_abs_lsb=float(np.abs(a_hw - a_ref).max()),
                lut_entries=(1 << cfg.lut_bits) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for lb in (4, 6, 8, 10, 12):
        cfg = dataclasses.replace(FixedConfig(), lut_bits=lb)
        r = analyse(cfg)
        rows.append((lb, r))
        print(f"lut_bits={lb:2d} ({r['lut_entries']:5d} entries): LUT+interp {r['lut_interp_max_lsb']:.3f} LSB, end-to-end max |err| {r['max_abs_lsb']:.3f} LSB(2^-16), "
              f"mean {r['mean_abs_lsb']:.3f}, max rel {r['max_rel']:.2e} "
              f"(alpha >= 1/255: {r['max_rel_above_thr']:.2e}), alpha max err {r['alpha_max_abs_lsb']:.3f} LSB")
    if a.out:
        with open(a.out, "w") as f:
            f.write("| LUT index bits | entries | LUT+interp only, max err (LSB) | end-to-end exp max abs err (LSB = 2^-16) | mean abs err | max rel err | max rel err (alpha >= 1/255 region) | alpha max abs err (LSB) |\n")
            f.write("|---:|---:|---:|---:|---:|---:|---:|---:|\n")
            for lb, r in rows:
                f.write(f"| {lb} | {r['lut_entries']} | {r['lut_interp_max_lsb']:.3f} | {r['max_abs_lsb']:.3f} | {r['mean_abs_lsb']:.3f} | "
                        f"{r['max_rel']:.2e} | {r['max_rel_above_thr']:.2e} | {r['alpha_max_abs_lsb']:.3f} |\n")


if __name__ == "__main__":
    main()
