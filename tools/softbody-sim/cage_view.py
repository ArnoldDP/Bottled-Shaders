"""The cage (lattice) round the vagina, for Blender: the dump C:/OCM/capture/cage_<body>.bin (written while
C:/OCM/capture/dump_cage exists, when a cage is built) cut to the region round the canal, as an OBJ of the tetrahedra's edges per part,
plus the vagina's rest mesh from the capture, all in the body's skin space.

  python tools/softbody-sim/cage_view.py [--margin 3]
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from capture import load  # noqa: E402


def read_cage(path: Path):
    b = path.read_bytes()
    n, nt, npart = struct.unpack_from("<3I", b, 0)
    at = 12
    pts = np.frombuffer(b, np.float32, n * 4, at).reshape(n, 4)
    at += n * 16
    tets = np.frombuffer(b, np.uint32, nt * 4, at).reshape(nt, 4)
    at += nt * 16
    parts = []
    for _ in range(npart):
        (ln,) = struct.unpack_from("<I", b, at)
        at += 4
        name = b[at : at + ln].decode()
        at += ln
        fp, np_, ft, nt_ = struct.unpack_from("<4I", b, at)
        at += 16
        (cell,) = struct.unpack_from("<f", b, at)
        at += 4
        parts.append((name, fp, np_, ft, nt_, cell))
    return pts, tets, parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cage", default="C:/OCM/capture/cage_3BA.bin")
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--out", default="E:/bottled shaders/build/softbody-sim/cage")
    a = ap.parse_args()
    pts, tets, parts = read_cage(Path(a.cage))
    S = load(Path("C:/OCM/capture/seq"))
    v = S["3BA_Vagina"]
    lo, hi = v.rest_local.min(0) - a.margin, v.rest_local.max(0) + a.margin
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.obj"):
        f.unlink()
    P = pts[:, :3].astype(np.float64)
    inside = ((P >= lo) & (P <= hi)).all(1)
    for name, fp, np_, ft, nt_, cell in parts:
        T = tets[ft : ft + nt_]
        keep = inside[T].all(1)
        T = T[keep]
        if not len(T):
            continue
        e = np.concatenate([T[:, [0, 1]], T[:, [0, 2]], T[:, [0, 3]], T[:, [1, 2]], T[:, [1, 3]], T[:, [2, 3]]])
        e = np.unique(np.sort(e, 1), axis=0)
        used = np.unique(e)
        idx = np.full(len(P), -1)
        idx[used] = np.arange(len(used))
        with open(out / f"cage_{name}.obj", "w") as fo:
            for q in P[used]:
                fo.write(f"v {q[0]:.4f} {q[1]:.4f} {q[2]:.4f}\n")
            for i, j in idx[e] + 1:
                fo.write(f"l {i} {j}\n")
        print(f"{name}: cell {cell:.2f}, {len(T)} tetrahedra of {nt_} in the region")
    with open(out / "vagina_rest.obj", "w") as fo:
        for q in v.rest_local:
            fo.write(f"v {q[0]:.4f} {q[1]:.4f} {q[2]:.4f}\n")
        for i, j, k in v.tris + 1:
            fo.write(f"f {i} {j} {k}\n")
    pk = v.tube[:, 0, 3] >= 0 if getattr(v, "tube", None) is not None else np.zeros(v.count, bool)
    with open(out / "vagina_tube.obj", "w") as fo:
        for q in v.rest_local:
            fo.write(f"v {q[0]:.4f} {q[1]:.4f} {q[2]:.4f}\n")
        for i, j, k in v.tris[pk[v.tris].all(1)] + 1:
            fo.write(f"f {i} {j} {k}\n")
    c = v.rest_local.mean(0)
    (out / "centre.txt").write_text(f"{c[0]} {c[1]} {c[2]}")
    print("wrote", out)


if __name__ == "__main__":
    main()
