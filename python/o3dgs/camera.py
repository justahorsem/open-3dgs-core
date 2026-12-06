"""Pinhole camera (OpenCV convention: x right, y down, z forward), as used by gsplat."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    viewmat: np.ndarray  # [4,4] world -> camera
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], np.float32)

    @property
    def campos(self) -> np.ndarray:
        R = self.viewmat[:3, :3].astype(np.float64)
        t = self.viewmat[:3, 3].astype(np.float64)
        return (-R.T @ t).astype(np.float32)

    def to_json(self) -> dict:
        return dict(viewmat=self.viewmat.tolist(), fx=self.fx, fy=self.fy, cx=self.cx,
                    cy=self.cy, width=self.width, height=self.height)

    @staticmethod
    def from_json(d: dict) -> "Camera":
        return Camera(np.array(d["viewmat"], np.float32), float(d["fx"]), float(d["fy"]),
                      float(d["cx"]), float(d["cy"]), int(d["width"]), int(d["height"]))

    @staticmethod
    def load(path: str) -> "Camera":
        with open(path) as f:
            return Camera.from_json(json.load(f))

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_json(), f, indent=2)


def look_at(eye, target, up, width, height, fov_x_deg) -> Camera:
    """Build a camera at `eye` looking at `target`; `up` is the world up direction."""
    eye = np.asarray(eye, np.float64)
    f = np.asarray(target, np.float64) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, np.float64))
    r /= np.linalg.norm(r)
    d = np.cross(f, r)  # camera y axis points down
    R = np.stack([r, d, f], 0)  # rows: camera axes in world coords
    V = np.eye(4)
    V[:3, :3] = R
    V[:3, 3] = -R @ eye
    fx = 0.5 * width / np.tan(np.deg2rad(fov_x_deg) / 2)
    return Camera(V.astype(np.float32), float(fx), float(fx), width / 2.0, height / 2.0,
                  int(width), int(height))
