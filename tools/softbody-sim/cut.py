"""Cutting the slit open: triangles of a genital shape that bridge the slit's two walls (corners on both rest sides, B.w) where the
shaft can pass (|A.w - centre| inside the opening's reach, opening weight > 0) are dropped, as Cage.cpp would drop them from the
rider's index list. Then the walls part freely round the shaft.

  python tools/softbody-sim/cut.py [--frames 25 75 125]   # each cut x push variant: planes, folds, stretch, and the crack at rest
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import methods  # noqa: E402
import sim  # noqa: E402
from capture import load  # noqa: E402


def area(p, t):
    return np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1) / 2


def bridging(shape, gap=1.0, reach=1.0):
    """triangles with corners either side of the slit whose corners there lie within gap of each other across it (the walls nearly
    touching), inside the slit's reach (H.x/H.y) times reach"""
    O = shape.opening
    t = shape.tris
    Bw, Aw, H = O[:, 1, 3], O[:, 0, 3], O[:, 2]
    s = np.sign(Bw[t])
    spans = (s.max(1) > 0) & (s.min(1) < 0)
    width = Bw[t].max(1) - Bw[t].min(1)
    inside = (H[t, 2] > 0).all(1)
    along = Aw[t].mean(1)
    lim = (along <= H[t, 0].mean(1) * reach) & (along >= -H[t, 1].mean(1) * reach)
    return spans & (width < gap) & inside & lim


def crack(shape, frame, keep):
    """at rest (skinned, no shaft): the widest open edge the cut leaves, i.e. how far apart the two sides of a dropped triangle are"""
    rw = frame.world(shape.rest_local)
    t = shape.tris[~keep]
    if not len(t):
        return 0.0
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    sd = np.sign(shape.opening[e, 1, 3])
    e = e[sd[:, 0] != sd[:, 1]]
    return float(np.linalg.norm(rw[e[:, 0]] - rw[e[:, 1]], axis=1).max()) if len(e) else 0.0


def score(shape, frame, now, rw, t):
    a1, a0 = area(now, t), area(rw, t)
    plane = (a1 > 0.2) & (a1 > 4 * a0)
    reg = sim.region(shape)
    tt = t[reg[t].any(1)]
    nr, nn = sim.normals(rw, tt), sim.normals(now, tt)
    return {
        "planes": int(plane.sum()),
        "plane_area": round(float(a1[plane].sum()), 1),
        "folds": sim.folds(now, rw, tt),
        "stretched": int((sim.edge_ratio(now, rw, tt) > 3).sum()),
        "flipped": int((np.einsum("ni,ni->n", nn, nr) < 0).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="C:/OCM/capture/seq")
    ap.add_argument("--shape", default="3BA_Vagina")
    ap.add_argument("--frames", type=int, nargs="+", default=[25, 75, 125])
    ap.add_argument("--methods", nargs="+", default=["game", "sided0.6", "wrap", "ring_only"])
    ap.add_argument("--gaps", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    a = ap.parse_args()
    v = load(Path(a.seq))[a.shape]
    for gap in a.gaps:
        cut = bridging(v, gap) if gap > 0 else np.zeros(len(v.tris), bool)
        keep_t = v.tris[~cut]
        print(f"gap {gap}: drop {cut.sum()} tris, crack at rest {crack(v, v.frames[a.frames[0]], ~cut):.3f}")
        for m in a.methods:
            acc = {}
            for fi in a.frames:
                fr = v.frames[fi]
                rw = fr.world(v.rest_local)
                sc = score(v, fr, methods.METHODS[m](v, fr, rw), rw, keep_t)
                for k, x in sc.items():
                    acc[k] = acc.get(k, 0) + x / len(a.frames)
            print(f"   {m:12} " + " ".join(f"{k} {x:.1f}" for k, x in acc.items()))


if __name__ == "__main__":
    main()
