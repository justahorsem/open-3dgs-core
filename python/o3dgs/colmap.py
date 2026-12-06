"""Minimal COLMAP binary model reader (cameras.bin / images.bin) -> Camera objects."""
from __future__ import annotations

import struct

import numpy as np

from .camera import Camera

_NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def read_cameras(path):
    cams = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            params = struct.unpack("<" + "d" * _NPARAMS[model], f.read(8 * _NPARAMS[model]))
            cams[cid] = (model, w, h, params)
    return cams


def read_images(path):
    imgs = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid = struct.unpack("<i", f.read(4))[0]
            q = np.array(struct.unpack("<4d", f.read(32)))
            t = np.array(struct.unpack("<3d", f.read(24)))
            cid = struct.unpack("<i", f.read(4))[0]
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            npts = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * npts, 1)
            imgs[name.decode()] = (q, t, cid)
    return imgs


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def colmap_camera(sparse_dir: str, image_name: str, scale: float = 1.0) -> Camera:
    cams = read_cameras(f"{sparse_dir}/cameras.bin")
    q, t, cid = read_images(f"{sparse_dir}/images.bin")[image_name]
    model, w, h, prm = cams[cid]
    if model == 0:      # SIMPLE_PINHOLE f cx cy
        fx = fy = prm[0]; cx, cy = prm[1], prm[2]
    elif model == 1:    # PINHOLE fx fy cx cy
        fx, fy, cx, cy = prm
    else:
        raise ValueError(f"unsupported COLMAP camera model {model}")
    V = np.eye(4)
    V[:3, :3] = qvec2rotmat(q)
    V[:3, 3] = t
    return Camera(V.astype(np.float32), fx * scale, fy * scale, cx * scale, cy * scale,
                  int(round(w * scale)), int(round(h * scale)))


def crop_camera(cam: Camera, width: int, height: int) -> Camera:
    """Centre-crop the image plane to (width, height)."""
    ox = (cam.width - width) / 2.0
    oy = (cam.height - height) / 2.0
    return Camera(cam.viewmat, cam.fx, cam.fy, cam.cx - ox, cam.cy - oy, width, height)
