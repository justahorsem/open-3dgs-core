"""Train a 3DGS model on a NeRF-Synthetic (Blender) scene with gsplat, export it as an
INRIA-layout .ply, and evaluate it on the test split.

Follows the 3DGS recipe for the synthetic scenes (gsplat simple_trainer defaults):
100k random points in [-1.3, 1.3]^3, white background, L = 0.8 L1 + 0.2 (1 - SSIM),
SH degree raised every 1000 steps up to 3, gsplat DefaultStrategy densification
(refine 500..15000 every 100, opacity reset every 3000), 30k steps.

usage (GPU):
  python scripts/train_blender_gsplat.py --scene data/nerf_synthetic/lego --out data/lego_gsplat_30k.ply
Writes OUT (.ply) and OUT with .json (test-set PSNR/SSIM, Gaussian count, timings).

--device cpu --mock-raster runs a tiny dense PyTorch rasterizer instead of the CUDA
kernels; it exists only to smoke-test this script without a GPU.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from o3dgs.scene import Scene, save_ply  # noqa: E402

SH_C0 = 0.28209479177387814


# ----------------------------------------------------------------------------- data
def load_split(scene_dir, split, size, device, every=1):
    tr = json.load(open(os.path.join(scene_dir, f"transforms_{split}.json")))
    tr["frames"] = tr["frames"][::every]
    f = 0.5 * size / math.tan(0.5 * tr["camera_angle_x"])
    K = torch.tensor([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]], dtype=torch.float32)
    views, imgs = [], []
    for fr in tr["frames"]:
        c2w = np.array(fr["transform_matrix"], np.float64)
        c2w[:3, 1:3] *= -1                           # OpenGL -> OpenCV
        views.append(torch.tensor(np.linalg.inv(c2w), dtype=torch.float32))
        im = Image.open(os.path.join(scene_dir, fr["file_path"] + ".png")).convert("RGBA")
        if im.size != (size, size):
            im = im.resize((size, size), Image.LANCZOS)
        a = torch.from_numpy(np.asarray(im).astype(np.float32) / 255.0)
        imgs.append(a[..., :3] * a[..., 3:] + (1 - a[..., 3:]))     # composite on white
    return torch.stack(views).to(device), K.to(device), torch.stack(imgs).to(device)


# ----------------------------------------------------------------------------- SSIM
def _gauss(window=11, sigma=1.5, device="cpu"):
    x = torch.arange(window, dtype=torch.float32, device=device) - window // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, window, window).contiguous()


def ssim(a, b, win):
    """a, b: [1,3,H,W] in [0,1]; same-padding Gaussian SSIM (as in 3DGS)."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    p = win.shape[-1] // 2
    mu_a = F.conv2d(a, win, padding=p, groups=3)
    mu_b = F.conv2d(b, win, padding=p, groups=3)
    s_aa = F.conv2d(a * a, win, padding=p, groups=3) - mu_a ** 2
    s_bb = F.conv2d(b * b, win, padding=p, groups=3) - mu_b ** 2
    s_ab = F.conv2d(a * b, win, padding=p, groups=3) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * s_ab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (s_aa + s_bb + C2))
    return m.mean()


# ----------------------------------------------------------------------------- mock rasterizer (CPU smoke test only)
def mock_rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height,
                       sh_degree, backgrounds, **_):
    from gsplat.cuda._torch_impl import (_fully_fused_projection,
                                         _quat_scale_to_covar_preci, _spherical_harmonics)
    covars, _ = _quat_scale_to_covar_preci(quats, scales, compute_preci=False)
    radii, m2, depths, conics, _ = _fully_fused_projection(means, covars, viewmats, Ks, width, height)
    campos = torch.inverse(viewmats[0])[:3, 3]
    col = torch.clamp_min(_spherical_harmonics(sh_degree, means - campos, colors) + 0.5, 0.0)
    ys, xs = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    px = torch.stack([xs, ys], -1).reshape(-1, 2).float() + 0.5
    order = torch.argsort(depths[0])
    vis = (radii[0] > 0).all(-1)[order]
    d = m2[0][order][None] - px[:, None]                                       # [P,N,2]
    c = conics[0][order]
    sig = 0.5 * (c[:, 0] * d[..., 0] ** 2 + c[:, 2] * d[..., 1] ** 2) + c[:, 1] * d[..., 0] * d[..., 1]
    a = torch.clamp(opacities[order][None] * torch.exp(-sig), max=0.999)
    a = a * ((sig >= 0) & (a >= 1 / 255) & vis[None]).float()
    T = torch.cumprod(torch.cat([torch.ones_like(a[:, :1]), 1 - a[:, :-1]], 1), 1)
    w = a * T
    img = w @ col[order] + (T[:, -1:] * (1 - a[:, -1:])) * backgrounds
    info = dict(means2d=m2, radii=radii, width=width, height=height, n_cameras=1, gaussian_ids=None)
    return img.reshape(1, height, width, 3), None, info


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--size", type=int, default=800)
    ap.add_argument("--init-points", type=int, default=100000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mock-raster", action="store_true")
    ap.add_argument("--refine-start", type=int, default=500)
    ap.add_argument("--refine-stop", type=int, default=15000)
    ap.add_argument("--refine-every", type=int, default=100)
    ap.add_argument("--reset-every", type=int, default=3000)
    ap.add_argument("--sh-every", type=int, default=1000)
    ap.add_argument("--eval-views", type=int, default=0, help="0 = all selected test views")
    ap.add_argument("--eval-every", type=int, default=1, help="evaluate test frames i %% k == 0 (8 = 25 views)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = a.device
    if a.mock_raster:
        raster = mock_rasterization
    else:
        from gsplat import rasterization as raster
    from gsplat.strategy import DefaultStrategy

    t0 = time.time()
    viewmats, K, images = load_split(a.scene, "train", a.size, dev)
    centers = torch.inverse(viewmats)[:, :3, 3]
    scene_scale = float((centers - centers.mean(0)).norm(dim=-1).max()) * 1.1
    print(f"[train] {len(images)} train views {a.size}x{a.size}, scene_scale {scene_scale:.3f}", flush=True)

    # ---- init: random points in the 3DGS synthetic box
    N = a.init_points
    pts = (torch.rand(N, 3, device=dev) * 2.6 - 1.3)
    rgb = torch.rand(N, 3, device=dev)
    with torch.no_grad():                                   # scale = mean distance to 3 nearest neighbours
        dists = []
        for i in range(0, N, 4096):
            dd = torch.cdist(pts[i:i + 4096], pts)
            dists.append(dd.topk(4, largest=False).values[:, 1:].mean(-1))
        d3 = torch.cat(dists).clamp_min(1e-7)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(pts),
        "scales": torch.nn.Parameter(torch.log(d3)[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.rand(N, 4, device=dev)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.1, device=dev))),
        "sh0": torch.nn.Parameter(((rgb - 0.5) / SH_C0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(N, 15, 3, device=dev)),
    })
    lrs = dict(means=1.6e-4 * scene_scale, scales=5e-3, quats=1e-3, opacities=5e-2,
               sh0=2.5e-3, shN=2.5e-3 / 20)
    optim = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
             for k, lr in lrs.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(optim["means"], gamma=0.01 ** (1.0 / a.steps))
    strategy = DefaultStrategy(refine_start_iter=a.refine_start, refine_stop_iter=a.refine_stop,
                               refine_every=a.refine_every, reset_every=a.reset_every, verbose=False)
    strategy.check_sanity(params, optim)
    state = strategy.initialize_state(scene_scale=scene_scale)
    bg = torch.ones(1, 3, device=dev)
    win = _gauss(device=dev)

    for step in range(a.steps):
        i = np.random.randint(len(images))
        deg = min(step // a.sh_every, 3)
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        img, _, info = raster(
            means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]), colors=colors,
            viewmats=viewmats[i:i + 1], Ks=K[None], width=a.size, height=a.size, sh_degree=deg,
            near_plane=0.01, far_plane=1e10, packed=False, backgrounds=bg,
            rasterize_mode="classic", render_mode="RGB")
        strategy.step_pre_backward(params, optim, state, step, info)
        pred = img[0].permute(2, 0, 1)[None]
        gt = images[i].permute(2, 0, 1)[None]
        l1 = (pred - gt).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim(pred, gt, win))
        loss.backward()
        for o in optim.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(params, optim, state, step, info, packed=False)
        if step % 1000 == 0 or step == a.steps - 1:
            print(f"[train] step {step:6d}  loss {loss.item():.4f}  l1 {l1.item():.4f}  "
                  f"N {len(params['means']):,}  sh {deg}  {time.time() - t0:.0f}s", flush=True)
    t_train = time.time() - t0

    # ---- export (activated values, INRIA layout)
    with torch.no_grad():
        sc = Scene(params["means"].detach().cpu().numpy(),
                   F.normalize(params["quats"], dim=-1).detach().cpu().numpy(),
                   torch.exp(params["scales"]).detach().cpu().numpy(),
                   torch.sigmoid(params["opacities"]).detach().cpu().numpy(),
                   torch.cat([params["sh0"], params["shN"]], 1).detach().cpu().numpy())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_ply(a.out, sc)

    # ---- evaluate on the test split
    tv, tK, timgs = load_split(a.scene, "test", a.size, dev, every=a.eval_every)
    n_eval = len(timgs) if a.eval_views <= 0 else min(a.eval_views, len(timgs))
    psnrs, ssims = [], []
    with torch.no_grad():
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        for i in range(n_eval):
            img, _, _ = raster(
                means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
                opacities=torch.sigmoid(params["opacities"]), colors=colors,
                viewmats=tv[i:i + 1], Ks=tK[None], width=a.size, height=a.size, sh_degree=3,
                near_plane=0.01, far_plane=1e10, packed=False, backgrounds=bg,
                rasterize_mode="classic", render_mode="RGB")
            pred = img[0].clamp(0, 1)
            mse = ((pred - timgs[i]) ** 2).mean()
            psnrs.append(float(-10 * torch.log10(mse)))
            ssims.append(float(ssim(pred.permute(2, 0, 1)[None], timgs[i].permute(2, 0, 1)[None], win)))
    rep = dict(scene=os.path.basename(os.path.normpath(a.scene)), steps=a.steps, size=a.size,
               eval_every=a.eval_every,
               gaussians=int(len(params["means"])), train_seconds=round(t_train, 1),
               test_views=n_eval, test_psnr=float(np.mean(psnrs)), test_ssim=float(np.mean(ssims)),
               ply=os.path.abspath(a.out))
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
