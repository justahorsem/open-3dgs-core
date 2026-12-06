"""Procedural, MIT-licensed demo scene (no external data needed).

A checkerboard floor of flat Gaussians, three shells (sphere, torus, cube edges)
and a translucent cloud, with degree-1 SH so colours are view dependent.
"""
from __future__ import annotations

import numpy as np

from .camera import Camera, look_at
from .scene import Scene

SH_C0 = 0.28209479177387814


def _rgb_to_dc(rgb):
    return (np.asarray(rgb, np.float32) - 0.5) / SH_C0


def _rand_quats(rng, n):
    q = rng.normal(size=(n, 4)).astype(np.float32)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _quat_from_normal(nrm):
    """Rotation taking +z to nrm (so a Gaussian flat in z becomes a surfel)."""
    z = np.array([0, 0, 1.0])
    out = []
    for v in nrm:
        v = v / np.linalg.norm(v)
        c = np.dot(z, v)
        if c < -0.9999:
            out.append([0, 1, 0, 0])
            continue
        ax = np.cross(z, v)
        w = 1 + c
        q = np.array([w, *ax])
        out.append(q / np.linalg.norm(q))
    return np.asarray(out, np.float32)


def make_scene(seed: int = 7) -> Scene:
    rng = np.random.default_rng(seed)
    parts = []

    def add(means, quats, scales, opac, rgb, sh1=None):
        n = len(means)
        sh = np.zeros((n, 4, 3), np.float32)
        sh[:, 0, :] = _rgb_to_dc(rgb)
        if sh1 is not None:
            sh[:, 1:, :] = sh1
        parts.append((np.asarray(means, np.float32), np.asarray(quats, np.float32),
                      np.asarray(scales, np.float32), np.asarray(opac, np.float32), sh))

    # floor: 64x64 checker of flat Gaussians at y = 0 (y is up in this scene)
    g = np.linspace(-4, 4, 64)
    X, Z = np.meshgrid(g, g)
    m = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], 1)
    chk = ((np.floor(X.ravel() / 1.0) + np.floor(Z.ravel() / 1.0)) % 2).astype(bool)
    rgb = np.where(chk[:, None], [0.85, 0.82, 0.75], [0.25, 0.28, 0.35])
    q = _quat_from_normal(np.tile([0, 1.0, 0], (len(m), 1)))
    add(m, q, np.tile([0.075, 0.075, 0.004], (len(m), 1)), np.full(len(m), 0.97), rgb)

    # sphere shell (red, glossy view-dependence)
    n = 3000
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ctr = np.array([-1.2, 1.0, 0.3])
    add(ctr + 0.9 * d, _quat_from_normal(d), np.tile([0.07, 0.07, 0.01], (n, 1)),
        np.full(n, 0.95), np.clip([0.85, 0.2, 0.15] + 0.08 * d[:, 1:2], 0, 1),
        sh1=np.broadcast_to(np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0, 0, 0]], np.float32), (n, 3, 3)))

    # torus (teal)
    n = 3500
    u, v = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
    R, r = 0.8, 0.28
    p = np.stack([(R + r * np.cos(v)) * np.cos(u), r * np.sin(v), (R + r * np.cos(v)) * np.sin(u)], 1)
    nrm = np.stack([np.cos(v) * np.cos(u), np.sin(v), np.cos(v) * np.sin(u)], 1)
    rot = np.array([[1, 0, 0], [0, np.cos(1.1), -np.sin(1.1)], [0, np.sin(1.1), np.cos(1.1)]])
    p, nrm = p @ rot.T, nrm @ rot.T
    add(p + [1.3, 1.1, -0.4], _quat_from_normal(nrm), np.tile([0.06, 0.06, 0.01], (n, 1)),
        np.full(n, 0.9), np.clip(0.55 + 0.35 * np.stack([0.1 * np.sin(u), 0.8 + 0 * u, 0.7 + 0.2 * np.cos(v)], 1) - 0.2, 0, 1))

    # cube edges (yellow sticks of elongated Gaussians)
    n = 1200
    t = rng.uniform(-0.5, 0.5, n)
    e = rng.integers(0, 12, n)
    corners = []
    for ax in range(3):
        for a in (-0.5, 0.5):
            for b in (-0.5, 0.5):
                o = [a, b]
                c = np.zeros((n, 3))
                c[:, ax] = t
                c[:, (ax + 1) % 3] = o[0]
                c[:, (ax + 2) % 3] = o[1]
                corners.append(c)
    c = np.stack(corners, 0)[e, np.arange(n)]
    add(c * 1.1 + [0.1, 0.55, 1.4], _rand_quats(rng, n), np.tile([0.035, 0.035, 0.035], (n, 1)),
        np.full(n, 0.9), np.tile([0.95, 0.8, 0.2], (n, 1)))

    # translucent cloud (large, low opacity, bluish) -- exercises deep lists
    n = 900
    p = rng.normal(size=(n, 3)) * [1.6, 0.4, 1.0] + [0.0, 2.4, -1.5]
    add(p, _rand_quats(rng, n), rng.uniform(0.08, 0.3, (n, 3)), rng.uniform(0.05, 0.25, n),
        np.clip(rng.normal([0.6, 0.75, 0.95], 0.05, (n, 3)), 0, 1))

    means = np.concatenate([a[0] for a in parts])
    quats = np.concatenate([a[1] for a in parts])
    scales = np.concatenate([a[2] for a in parts])
    opac = np.concatenate([a[3] for a in parts])
    sh = np.concatenate([a[4] for a in parts])
    return Scene(means, quats, scales, opac, sh)


def default_camera(width: int = 256, height: int = 256) -> Camera:
    # y-up scene; camera "up" is +y, image y points down
    return look_at([3.2, 3.0, 4.6], [0.0, 0.8, 0.0], [0, 1, 0], width, height, 55)
