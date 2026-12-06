"""Randomised RTL-vs-golden regression.

For several RTL configurations (sort key width, segment capacity, relaxed skip
threshold) and random scenes, run the Verilator model with random input/output
back-pressure and require a bit-exact match with the golden model, plus equal
blend counts.  Backgrounds vary (black / white / >1).  Small CAP values force multi-segment tiles; the scenes include
empty tiles, huge Gaussians, near-opaque stacks and depth ties.

usage: python tests/test_rtl_random.py [--quick]
"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
from o3dgs.camera import look_at  # noqa: E402
from o3dgs.scene import Scene, save_ply  # noqa: E402


def random_scene(rng, n):
    means = rng.normal(size=(n, 3)).astype(np.float32) * [1.5, 1.0, 1.0]
    scales = np.exp(rng.normal(-2.5, 0.9, size=(n, 3))).astype(np.float32)
    big = rng.random(n) < 0.03                       # a few huge splats
    scales[big] *= 20
    quats = rng.normal(size=(n, 4)).astype(np.float32)
    opac = rng.choice([0.02, 0.3, 0.7, 0.99, 1.0], size=n).astype(np.float32)
    sh = rng.normal(0, 0.8, size=(n, 4, 3)).astype(np.float32)
    sh[:, 0] = rng.normal(0, 2.0, size=(n, 3))      # colours well outside [0,1] too
    ties = rng.random(n) < 0.1                       # exact depth duplicates
    means[ties] = means[0]
    # leave the left part of the image empty
    means[:, 0] = np.where(means[:, 0] < -1.0, means[:, 0] + 2.5, means[:, 0])
    return Scene(means, quats, scales, opac, sh)


def run(cmd, **kw):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
    return r


def main():
    quick = "--quick" in sys.argv
    configs = [dict(KEY_BITS=24, CAP=2048, TSKIP=0, LANES=2), dict(KEY_BITS=16, CAP=64, TSKIP=0, LANES=2),
               dict(KEY_BITS=32, CAP=128, TSKIP=256, LANES=2), dict(KEY_BITS=24, CAP=2048, TSKIP=0, LANES=1),
               dict(KEY_BITS=8, CAP=32, TSKIP=0, LANES=1), dict(KEY_BITS=24, CAP=128, TSKIP=1024, LANES=1)]
    if quick:
        configs = configs[:2]
    seeds = [1, 2] if quick else [1, 2, 3]
    fails = 0
    for cfg in configs:
        tag = f"k{cfg['KEY_BITS']}_c{cfg['CAP']}_t{cfg['TSKIP']}_l{cfg['LANES']}"
        r = run(["make", "sim"] + [f"{k}={v}" for k, v in cfg.items()])
        if r.returncode:
            print(f"[{tag}] build failed"); fails += 1; continue
        for seed in seeds:
            rng = np.random.default_rng(seed)
            d = os.path.join(ROOT, "out", "regress", f"{tag}_s{seed}")
            os.makedirs(d, exist_ok=True)
            save_ply(os.path.join(d, "scene.ply"), random_scene(rng, int(rng.integers(300, 3000))))
            w, h = [(64, 48), (96, 64), (128, 96)][seed % 3]
            look_at([0, 0, -6], [0, 0, 0], [0, -1, 0], w, h, 50).save(os.path.join(d, "cam.json"))
            r = run([sys.executable, "-m", "o3dgs.cli", "prep", "--ply", f"{d}/scene.ply",
                     "--cam", f"{d}/cam.json", "--outdir", d, "--key-bits", str(cfg["KEY_BITS"]),
                     "--seg-cap", str(cfg["CAP"]), "--tskip", str(cfg["TSKIP"]),
                     "--bg", ["", "1,1,1", "0.25,0.5,1.5"][seed % 3]],
                    env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python")))
            if r.returncode:
                fails += 1; continue
            m = json.load(open(f"{d}/meta.json"))
            sim = os.path.join(ROOT, "build", tag + "_O1", "Vo3dgs_top")
            thr = ["--in-throttle", str(20 * seed), "--out-throttle", str(30), "--seed", str(seed),
                   "--bg", ",".join(map(str, m["bg_fx"]))]
            r = run([sim, f"{d}/stream.bin", str(m["tiles_x"]), str(m["tiles_y"]), f"{d}/rtl.rgb",
                     f"{d}/perf.json"] + thr)
            if r.returncode:
                print(f"[{tag} seed {seed}] simulation failed"); fails += 1; continue
            r = run([sys.executable, "-m", "o3dgs.cli", "compare", "--outdir", d],
                    env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python")))
            rep = json.load(open(f"{d}/report.json"))
            ok = r.returncode == 0 and rep["rates"]["blends_match_golden"]
            fails += not ok
            print(f"[{tag} seed {seed}] {w}x{h} pairs={m['pairs']} segments={m['segments']} "
                  f"max_err={rep['rtl_vs_golden']['max_err']} blends_match={rep['rates']['blends_match_golden']} "
                  f"-> {'PASS' if ok else 'FAIL'}")
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
