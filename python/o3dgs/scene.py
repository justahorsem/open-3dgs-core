"""3DGS scene container and PLY I/O (INRIA / gsplat layout)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Scene:
    means: np.ndarray      # [N,3] float32, world space
    quats: np.ndarray      # [N,4] float32, (w,x,y,z), not necessarily normalized
    scales: np.ndarray     # [N,3] float32, activated (exp already applied)
    opacities: np.ndarray  # [N]   float32, activated (sigmoid already applied)
    sh: np.ndarray         # [N,K,3] float32, K = (deg+1)^2

    @property
    def n(self) -> int:
        return self.means.shape[0]

    @property
    def sh_degree(self) -> int:
        return int(round(np.sqrt(self.sh.shape[1]))) - 1

    def subset(self, idx) -> "Scene":
        return Scene(self.means[idx], self.quats[idx], self.scales[idx],
                     self.opacities[idx], self.sh[idx])


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_ply(path: str) -> Scene:
    """Load a pretrained 3DGS .ply (binary_little_endian, float32 properties)."""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        n = 0
        props = []
        for line in header:
            tok = line.split()
            if tok[:2] == ["element", "vertex"]:
                n = int(tok[2])
            elif tok[:1] == ["property"]:
                if tok[1] != "float":
                    raise ValueError(f"unsupported property type: {line}")
                props.append(tok[2])
        if "format binary_little_endian 1.0" not in header:
            raise ValueError("only binary_little_endian PLY is supported")
        data = np.frombuffer(f.read(n * 4 * len(props)), dtype="<f4").reshape(n, len(props))
    col = {p: i for i, p in enumerate(props)}

    def g(name):
        return data[:, col[name]]

    means = np.stack([g("x"), g("y"), g("z")], 1)
    rest = sorted([p for p in props if p.startswith("f_rest_")], key=lambda s: int(s[7:]))
    k_rest = len(rest) // 3
    dc = np.stack([g("f_dc_0"), g("f_dc_1"), g("f_dc_2")], 1)[:, None, :]
    if k_rest:
        r = np.stack([g(p) for p in rest], 1).reshape(n, 3, k_rest).transpose(0, 2, 1)
        sh = np.concatenate([dc, r], 1)
    else:
        sh = dc
    scales = np.exp(np.stack([g("scale_0"), g("scale_1"), g("scale_2")], 1))
    quats = np.stack([g("rot_0"), g("rot_1"), g("rot_2"), g("rot_3")], 1)
    opac = _sigmoid(g("opacity"))
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    return Scene(f32(means), f32(quats), f32(scales), f32(opac), f32(sh))


def save_ply(path: str, s: Scene) -> None:
    """Write a scene in the INRIA layout (inverse activations applied)."""
    n, k, _ = s.sh.shape
    cols = [("x", s.means[:, 0]), ("y", s.means[:, 1]), ("z", s.means[:, 2])]
    cols += [(f"f_dc_{c}", s.sh[:, 0, c]) for c in range(3)]
    rest = s.sh[:, 1:, :].transpose(0, 2, 1).reshape(n, -1)
    cols += [(f"f_rest_{i}", rest[:, i]) for i in range(rest.shape[1])]
    o = np.clip(s.opacities.astype(np.float64), 1e-6, 1 - 1e-6)
    cols += [("opacity", np.log(o / (1 - o)))]
    cols += [(f"scale_{i}", np.log(s.scales[:, i])) for i in range(3)]
    cols += [(f"rot_{i}", s.quats[:, i]) for i in range(4)]
    hdr = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n"
    hdr += "".join(f"property float {c}\n" for c, _ in cols) + "end_header\n"
    arr = np.stack([np.asarray(v, np.float32) for _, v in cols], 1).astype("<f4")
    with open(path, "wb") as f:
        f.write(hdr.encode("ascii"))
        f.write(arr.tobytes())
