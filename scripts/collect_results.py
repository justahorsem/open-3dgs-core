"""Collect out/*/report.json + meta.json into a markdown results table.

usage: python scripts/collect_results.py out/run1 out/run2 ... > docs/results.md
"""
import json
import os
import sys


def row(d):
    rep = json.load(open(os.path.join(d, "report.json")))
    meta = json.load(open(os.path.join(d, "meta.json")))
    perf = rep.get("perf", {})
    q = rep.get("rates", {})
    gt = rep.get("fp32_vs_gt")
    return {
        "run": os.path.basename(d.rstrip("/")),
        "res": f"{meta['width']}x{meta['height']}",
        "gauss": meta["gaussians"],
        "pairs": meta["pairs"],
        "maxlist": meta["max_tile_len"],
        "segs": meta["segments"],
        "rtl_gold_max": rep["rtl_vs_golden"]["max_err"],
        "rtl_gold_mae": rep["rtl_vs_golden"]["mae"],
        "psnr_fp32": rep["rtl_vs_fp32"]["psnr"],
        "ssim_fp32": rep["rtl_vs_fp32"]["ssim"],
        "max_fp32": rep["rtl_vs_fp32"]["max_err"],
        "gt_fp32": gt["psnr"] if gt else None,
        "gt_rtl": rep["rtl_vs_gt"]["psnr"] if gt else None,
        "dpsnr": rep.get("delta_psnr_vs_gt_db"),
        "ssim_gt_rtl": rep["rtl_vs_gt"]["ssim"] if gt else None,
        "cycles": perf.get("cycles"),
        "fps": q.get("fps_at_200mhz"),
        "cull": q.get("cull_rate"),
        "skip": q.get("early_skip_rate_hw"),
        "skip_ideal": q.get("early_skip_rate_golden"),
        "pe_util": q.get("pe_utilisation"),
        "starve": q.get("raster_starve_frac"),
        "sort_busy": perf.get("sort_busy", 0) / max(perf.get("cycles", 1), 1),
        "mb": meta["bytes"] / 1e6,
        "cfg": meta["config"],
        "blends_ok": q.get("blends_match_golden"),
    }


def main():
    rows = [row(d) for d in sys.argv[1:]]
    out = []
    out.append("### 画质（RTL 输出）\n")
    out.append("| 运行 | 分辨率 | (高斯,Tile) 对 | 最长 Tile | 段数 | RTL vs 黄金模型 最大/平均误差 | RTL vs FP32 PSNR / SSIM / 最大误差 | 真值 PSNR：FP32 → RTL | ΔPSNR | RTL vs 真值 SSIM |")
    out.append("|---|---|---:|---:|---:|---|---|---|---:|---:|")
    for r in rows:
        gt = f"{r['gt_fp32']:.3f} → {r['gt_rtl']:.3f} dB" if r["gt_fp32"] is not None else "—"
        dp = f"{r['dpsnr']:+.3f} dB" if r["dpsnr"] is not None else "—"
        sg = f"{r['ssim_gt_rtl']:.4f}" if r["ssim_gt_rtl"] is not None else "—"
        out.append(f"| {r['run']} | {r['res']} | {r['pairs']:,} | {r['maxlist']:,} | {r['segs']:,} | "
                   f"{r['rtl_gold_max']} / {r['rtl_gold_mae']:.4f} LSB | {r['psnr_fp32']:.2f} dB / {r['ssim_fp32']:.5f} / {r['max_fp32']} LSB | "
                   f"{gt} | {dp} | {sg} |")
    out.append("\n### 性能（周期精确仿真，按 200 MHz 折算）\n")
    out.append("| 运行 | 配置 | 周期 | FPS@200MHz | 包围盒剔除率 | 早停跳过率 (硬件/理想) | 每拍发射子块数（上限=通道数） | 排序忙碌占比 | 光栅等待排序占比 | 输入 MB/帧 | 混合次数一致 |")
    out.append("|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|")
    for r in rows:
        c = r["cfg"]
        cfg = f"KEY={c['key_bits']} CAP={c['seg_cap']} TSKIP={c['tskip']}"
        out.append(f"| {r['run']} | {cfg} | {r['cycles']:,} | {r['fps']:.1f} | {r['cull']:.3f} | "
                   f"{r['skip']:.3f} / {r['skip_ideal']:.3f} | {r['pe_util']:.2f} | {r['sort_busy']:.2f} | "
                   f"{r['starve']:.3f} | {r['mb']:.1f} | {'是' if r['blends_ok'] else '否'} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
