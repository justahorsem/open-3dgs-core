"""M1 bit-width convergence sweep.

Varies one fixed-point parameter at a time around the default FixedConfig and
reports image quality against the FP32 reference and (if given) the GT photo.

usage: python scripts/sweep_bitwidths.py --ply P --view CAM.json:GT.png [--view ...] --out docs/sweep.md
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from o3dgs.camera import Camera  # noqa: E402
from o3dgs.fixed import FixedConfig, render_golden  # noqa: E402
from o3dgs.metrics import compare, psnr  # noqa: E402
from o3dgs.project import project  # noqa: E402
from o3dgs.ref_fp32 import render_fp32, to_u8  # noqa: E402
from o3dgs.scene import load_ply  # noqa: E402
from o3dgs.tiles import bin_tiles  # noqa: E402

D = FixedConfig()
SWEEP = [("default", {})]
SWEEP += [(f"key_bits={v}", dict(key_bits=v)) for v in (8, 16, 32)]
SWEEP += [(f"mean_fb={v}", dict(mean_fb=v)) for v in (2, 4, 6)]
SWEEP += [(f"conic_mw={v}", dict(conic_mw=v)) for v in (8, 10, 12)]
SWEEP += [(f"lut_bits={v}", dict(lut_bits=v)) for v in (4, 6)]
SWEEP += [(f"sigma_fb={v}", dict(sigma_fb=v, lut_bits=min(D.lut_bits, v))) for v in (8, 10)]
SWEEP += [(f"p={v}", dict(p=v)) for v in (10, 12, 14)]
SWEEP += [(f"color_fb={v}", dict(color_fb=v, color_w=v + 3)) for v in (5, 7, 9)]
SWEEP += [("color_w=12 (max 2.0)", dict(color_w=12)), ("mean_w=20 (+-2048 px)", dict(mean_w=20))]
SWEEP += [("tskip=2^-8", dict(tskip=256)), ("tskip=2^-6", dict(tskip=1024))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--view", action="append", required=True, help="cam.json[:gt.png]")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sc = load_ply(a.ply)
    views = []
    for v in a.view:
        cam_p, _, gt_p = v.partition(":")
        cam = Camera.load(cam_p)
        p = project(sc, cam)
        b = bin_tiles(p, cam.width, cam.height)
        ref = to_u8(render_fp32(p, b)[0])
        gt = np.asarray(Image.open(gt_p).convert("RGB")) if gt_p else None
        views.append((os.path.basename(cam_p), p, b, ref, gt))
        print(f"view {cam_p}: FP32 vs GT {psnr(ref, gt) if gt is not None else float('nan'):.3f} dB", flush=True)
    rows = []
    for name, kw in SWEEP:
        cfg = dataclasses.replace(D, **kw)
        t = time.time()
        res = []
        for vn, p, b, ref, gt in views:
            img, st = render_golden(p, b, cfg)
            c = compare(img, ref)
            dp = (psnr(ref, gt) - psnr(img, gt)) if gt is not None else float("nan")
            skip = st["subpairs_frozen"] / max(st["subpairs_total"] - st["subpairs_culled"], 1)
            res.append(dict(c, dpsnr_gt=dp, skip=skip, evals=st["subpairs_eval"]))
        row = dict(name=name, kw=kw,
                   psnr_fp32=float(np.mean([r["psnr"] for r in res])),
                   ssim_fp32=float(np.min([r["ssim"] for r in res])),
                   max_err=int(np.max([r["max_err"] for r in res])),
                   mae=float(np.mean([r["mae"] for r in res])),
                   dpsnr_gt=float(np.max([r["dpsnr_gt"] for r in res])),
                   skip=float(np.mean([r["skip"] for r in res])),
                   evals=int(np.sum([r["evals"] for r in res])))
        rows.append(row)
        print(f"{name:24s} PSNR(vs FP32) {row['psnr_fp32']:6.2f}  SSIM {row['ssim_fp32']:.5f}  "
              f"max {row['max_err']:3d}  dPSNR(GT) {row['dpsnr_gt']:+.4f}  skip {row['skip']:.3f}  "
              f"({time.time() - t:.0f}s)", flush=True)
    with open(a.out.replace(".md", ".json"), "w") as f:
        json.dump(dict(views=a.view, rows=rows), f, indent=2)
    with open(a.out, "w") as f:
        f.write("| config | PSNR vs FP32 (dB) | min SSIM vs FP32 | max err (LSB) | MAE (LSB) | worst ΔPSNR vs GT (dB) | early-skip rate |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            f.write(f"| {r['name']} | {r['psnr_fp32']:.2f} | {r['ssim_fp32']:.5f} | {r['max_err']} | "
                    f"{r['mae']:.4f} | {r['dpsnr_gt']:+.4f} | {r['skip']:.3f} |\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
