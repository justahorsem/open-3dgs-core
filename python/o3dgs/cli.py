"""Command line front end.

  python -m o3dgs.cli synth   --ply scenes/synthetic.ply --cam scenes/synthetic_cam.json
  python -m o3dgs.cli prep    --ply P --cam C --outdir D        # stream + FP32 ref + golden
  python -m o3dgs.cli compare --outdir D [--gt gt.png]          # RTL vs golden vs FP32 (+GT)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np
from PIL import Image

from .camera import Camera
from .fixed import FixedConfig, bg_fixed, render_golden
from .metrics import compare
from .project import project
from .ref_fp32 import render_fp32, to_u8
from .scene import load_ply, save_ply
from .stream import build_stream
from .tiles import bin_tiles


def _cfg(a) -> FixedConfig:
    return FixedConfig(key_bits=a.key_bits, seg_cap=a.seg_cap, tskip=a.tskip)


def cmd_synth(a):
    from .synth import default_camera, make_scene
    os.makedirs(os.path.dirname(a.ply) or ".", exist_ok=True)
    save_ply(a.ply, make_scene())
    default_camera(a.size, a.size).save(a.cam)
    print(f"wrote {a.ply} and {a.cam}")


def cmd_prep(a):
    os.makedirs(a.outdir, exist_ok=True)
    t0 = time.time()
    sc = load_ply(a.ply)
    cam = Camera.load(a.cam)
    p = project(sc, cam)
    b = bin_tiles(p, cam.width, cam.height)
    cfg = _cfg(a)
    print(f"[prep] {sc.n} Gaussians, {cam.width}x{cam.height}, {b.n_tiles} tiles, "
          f"{len(b.pair_gid)} (Gaussian,tile) pairs, max/tile {b.counts().max()}")
    data, info = build_stream(p, b, cfg)
    with open(os.path.join(a.outdir, "stream.bin"), "wb") as f:
        f.write(data)
    t1 = time.time()
    bg = [float(x) for x in a.bg.split(",")] if a.bg else None
    ref, _ = render_fp32(p, b, background=bg)
    ref8 = to_u8(ref)
    Image.fromarray(ref8).save(os.path.join(a.outdir, "ref_fp32.png"))
    t2 = time.time()
    gold, st = render_golden(p, b, cfg, background=bg)
    Image.fromarray(gold).save(os.path.join(a.outdir, "golden.png"))
    t3 = time.time()
    meta = dict(info, ply=os.path.abspath(a.ply), cam=os.path.abspath(a.cam), width=cam.width,
                height=cam.height, gaussians=sc.n, pairs=int(len(b.pair_gid)),
                config=dataclasses.asdict(cfg), golden_stats=st, background=bg,
                bg_fx=[int(v) for v in bg_fixed(bg, cfg)],
                golden_vs_fp32=compare(gold, ref8),
                time_s=dict(stream=round(t1 - t0, 2), fp32=round(t2 - t1, 2), golden=round(t3 - t2, 2)))
    with open(os.path.join(a.outdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    g = meta["golden_vs_fp32"]
    print(f"[prep] stream {info['beats']} beats ({info['bytes']/1e6:.1f} MB), {info['segments']} segments")
    print(f"[prep] golden vs FP32: PSNR {g['psnr']:.2f} dB  SSIM {g['ssim']:.4f}  "
          f"MAE {g['mae']:.4f}  max {g['max_err']} LSB")


def _heat(err: np.ndarray, vmax: float) -> np.ndarray:
    """Black -> red -> yellow -> white heat map of a [H,W] error image."""
    t = np.clip(err / vmax, 0, 1)
    r = np.clip(3 * t, 0, 1)
    g = np.clip(3 * t - 1, 0, 1)
    b = np.clip(3 * t - 2, 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def cmd_compare(a):
    meta = json.load(open(os.path.join(a.outdir, "meta.json")))
    W, H = meta["width"], meta["height"]
    rtl = np.fromfile(os.path.join(a.outdir, "rtl.rgb"), np.uint8).reshape(H, W, 3)
    Image.fromarray(rtl).save(os.path.join(a.outdir, "rtl.png"))
    gold = np.asarray(Image.open(os.path.join(a.outdir, "golden.png")).convert("RGB"))
    ref = np.asarray(Image.open(os.path.join(a.outdir, "ref_fp32.png")).convert("RGB"))
    rep = dict(rtl_vs_golden=compare(rtl, gold), rtl_vs_fp32=compare(rtl, ref),
               golden_vs_fp32=meta["golden_vs_fp32"])
    if a.gt:
        gt = np.asarray(Image.open(a.gt).convert("RGB"))
        rep["fp32_vs_gt"] = compare(ref, gt)
        rep["rtl_vs_gt"] = compare(rtl, gt)
        rep["delta_psnr_vs_gt_db"] = rep["fp32_vs_gt"]["psnr"] - rep["rtl_vs_gt"]["psnr"]
    perf_p = os.path.join(a.outdir, "perf.json")
    if os.path.exists(perf_p):
        perf = json.load(open(perf_p))
        rep["perf"] = perf
        st = meta["golden_stats"]
        sub_total = 16 * perf["records"]
        rep["rates"] = dict(
            cull_rate=st["subpairs_culled"] / max(st["subpairs_total"], 1),
            # denominator: (Gaussian, sub-tile) pairs left after box culling, known from the input stream
            early_skip_rate_hw=1 - perf["issue"] / max(st["subpairs_total"] - st["subpairs_culled"], 1),
            early_skip_rate_golden=st["subpairs_frozen"] / max(st["subpairs_total"] - st["subpairs_culled"], 1),
            records_dropped_tile_done=perf["dropped"],
            raster_starve_frac=perf["raster_starve"] / max(perf["cycles"], 1),
            pe_utilisation=perf["issue"] / max(perf["raster_busy"], 1),
            sort_vs_raster=perf["front_busy"] / max(perf["raster_busy"], 1),
            cycles_per_pixel=perf["cycles"] / (W * H),
            fps_at_200mhz=200e6 / max(perf["cycles"], 1),
            input_mbytes_per_frame=meta["bytes"] / 1e6,
            blends_match_golden=perf["blends"] == st["blends"],
        )
    with open(os.path.join(a.outdir, "report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    # mosaic: FP32 | RTL | |RTL-FP32| heat map (x4 amplified, 0..64 LSB)
    err = np.abs(rtl.astype(np.int32) - ref.astype(np.int32)).max(-1)
    mosaic = np.concatenate([ref, rtl, _heat(err, 16.0)], 1)
    Image.fromarray(mosaic).save(os.path.join(a.outdir, "mosaic.png"))
    r = rep["rtl_vs_golden"]
    print(f"[compare] RTL vs golden : MAE {r['mae']:.4f}  max {r['max_err']} LSB  "
          f"differing pixels {r['n_diff']}")
    r = rep["rtl_vs_fp32"]
    print(f"[compare] RTL vs FP32   : PSNR {r['psnr']:.2f} dB  SSIM {r['ssim']:.4f}  "
          f"MAE {r['mae']:.4f}  max {r['max_err']} LSB")
    if a.gt:
        print(f"[compare] vs ground truth: FP32 {rep['fp32_vs_gt']['psnr']:.3f} dB, RTL "
              f"{rep['rtl_vs_gt']['psnr']:.3f} dB, dPSNR {rep['delta_psnr_vs_gt_db']:+.3f} dB")
    if "rates" in rep:
        q = rep["rates"]
        print(f"[compare] cycles {rep['perf']['cycles']:,}  ({q['cycles_per_pixel']:.2f}/px, "
              f"{q['fps_at_200mhz']:.1f} FPS @200 MHz)  PE util {q['pe_utilisation']:.3f}  "
              f"sort/raster busy {q['sort_vs_raster']:.2f}")
        print(f"[compare] sub-tile cull {q['cull_rate']:.3f}  early-skip hw {q['early_skip_rate_hw']:.3f} "
              f"(ideal {q['early_skip_rate_golden']:.3f})  blends==golden: {q['blends_match_golden']}")
    ok = rep["rtl_vs_golden"]["max_err"] == 0
    print("[compare] PASS: RTL is bit-exact with the golden model" if ok else
          "[compare] FAIL: RTL differs from the golden model")
    sys.exit(0 if ok else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="o3dgs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth")
    s.add_argument("--ply", default="scenes/synthetic.ply")
    s.add_argument("--cam", default="scenes/synthetic_cam.json")
    s.add_argument("--size", type=int, default=256)
    s.set_defaults(fn=cmd_synth)
    s = sub.add_parser("prep")
    s.add_argument("--ply", required=True)
    s.add_argument("--cam", required=True)
    s.add_argument("--outdir", required=True)
    s.add_argument("--key-bits", type=int, default=FixedConfig.key_bits)
    s.add_argument("--seg-cap", type=int, default=FixedConfig.seg_cap)
    s.add_argument("--tskip", type=int, default=0)
    s.add_argument("--bg", default="", help="background RGB in [0,1], e.g. 1,1,1 (default black)")
    s.set_defaults(fn=cmd_prep)
    s = sub.add_parser("compare")
    s.add_argument("--outdir", required=True)
    s.add_argument("--gt", default=None)
    s.set_defaults(fn=cmd_compare)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
