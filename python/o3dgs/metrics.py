"""Image metrics on 8-bit RGB images (no SciPy / skimage dependency)."""
from __future__ import annotations

import numpy as np


def psnr(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(data_range ** 2 / mse))


def _gauss_filter(img: np.ndarray, sigma: float = 1.5, size: int = 11) -> np.ndarray:
    x = np.arange(size) - size // 2
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    # 'valid' separable convolution (same as skimage gaussian_weights=True, crop)
    h = sum(k[i] * img[:, i:img.shape[1] - size + 1 + i] for i in range(size))
    return sum(k[i] * h[i:h.shape[0] - size + 1 + i, :] for i in range(size))


def ssim(a: np.ndarray, b: np.ndarray, data_range: float = 255.0) -> float:
    """Mean SSIM over RGB channels, Gaussian window (sigma 1.5), Wang et al. constants."""
    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    vals = []
    for c in range(a.shape[2]):
        x, y = a[..., c].astype(np.float64), b[..., c].astype(np.float64)
        mx, my = _gauss_filter(x), _gauss_filter(y)
        sxx = _gauss_filter(x * x) - mx * mx
        syy = _gauss_filter(y * y) - my * my
        sxy = _gauss_filter(x * y) - mx * my
        s = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
        vals.append(s.mean())
    return float(np.mean(vals))


def compare(test: np.ndarray, ref: np.ndarray) -> dict:
    d = np.abs(test.astype(np.int64) - ref.astype(np.int64))
    return dict(psnr=psnr(test, ref), ssim=ssim(test, ref), mae=float(d.mean()),
                max_err=int(d.max()), n_diff=int((d > 0).any(-1).sum()))
