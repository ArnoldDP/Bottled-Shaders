"""The canal tube (vertices over a unit from the body's skin, Cage.cpp's pocket rule) opens with the plain ring (its roof and floor go
over the shaft); the outer slit (on the skin) is cut open and its walls wrap their own sides. Scores each blend, with and without the
cut limited to the slit's skin.

  python tools/softbody-sim/split.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cut  # noqa: E402
import methods  # noqa: E402
from capture import load  # noqa: E402


def pocket_mask(v, body):
    try:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(body.rest_local).query(v.rest_local)
    except ImportError:
        d = np.array([np.linalg.norm(body.rest_local - q, axis=1).min() for q in v.rest_local])
    return d > 1.0


def blend(v, fr, rw, pocket, tube_m, slit_m, soft):
    t = methods.METHODS[tube_m](v, fr, rw)
    s = methods.METHODS[slit_m](v, fr, rw)
    w = pocket.astype(float)
    if soft:  # smooth the mask over the mesh so the two pushes meet without a step
        e = np.concatenate([v.tris[:, [0, 1]], v.tris[:, [1, 2]], v.tris[:, [2, 0]]])
        e = np.concatenate([e, e[:, ::-1]])
        deg = np.maximum(np.bincount(e[:, 0], minlength=len(w)), 1)
        for _ in range(soft):
            acc = np.zeros_like(w)
            np.add.at(acc, e[:, 0], w[e[:, 1]])
            w = 0.5 * w + 0.5 * acc / deg
    return w[:, None] * t + (1 - w[:, None]) * s


def main():
    S = load(Path("C:/OCM/capture/seq"))
    v, body = S["3BA_Vagina"], S["3BA"]
    pocket = pocket_mask(v, body)
    br = cut.bridging(v, 1.0)
    skin_cut = br & ~pocket[v.tris].any(1)
    print(f"pocket {pocket.sum()} of {len(pocket)} vertices; bridging {br.sum()}, of them on the slit's skin {skin_cut.sum()}")
    for cname, cmask in (("none", np.zeros(len(v.tris), bool)), ("skin", skin_cut)):
        t = v.tris[~cmask]
        for tube_m in ("ring_only", "oval"):
            for slit_m in ("w2_0.5_2.5", "sided0.6"):
                for soft in (0, 6):
                    acc = {}
                    for fi in (25, 75, 125):
                        fr = v.frames[fi]
                        rw = fr.world(v.rest_local)
                        sc = cut.score(v, fr, blend(v, fr, rw, pocket, tube_m, slit_m, soft), rw, t)
                        for k, x in sc.items():
                            acc[k] = acc.get(k, 0) + x / 3
                    print(f"cut {cname:4} tube {tube_m:9} slit {slit_m:10} soft {soft} | " + " ".join(f"{k} {x:.1f}" for k, x in acc.items()))


if __name__ == "__main__":
    main()
