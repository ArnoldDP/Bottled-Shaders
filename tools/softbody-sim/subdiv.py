"""Would a finer genital mesh open better? Each triangle split into 4 (once or twice), new vertices blended from their edge's two
ends: rest position, skinning rows, as drawn, the opening coordinates (weld bits dropped). Scores and exports the original and the
split mesh under the same push, the slit's skin cut as in game (MakeCut, tube left whole).

  python tools/softbody-sim/subdiv.py [--levels 0 1 2] [--export 75]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cut  # noqa: E402
import methods  # noqa: E402
import split  # noqa: E402
from capture import Frame, Shape, load  # noqa: E402


def split_once(tris, cutmask):
    """each triangle into 4 at its edges' midpoints: (new tris, parent tris' cut flag carried, edge list (a, b) per new vertex)"""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e.sort(axis=1)
    uniq, inv = np.unique(e, axis=0, return_inverse=True)
    inv = inv.ravel()
    n0 = tris.max() + 1
    T = len(tris)
    m01, m12, m20 = (n0 + inv[:T]), (n0 + inv[T:2 * T]), (n0 + inv[2 * T:])
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    new = np.concatenate([np.stack([a, m01, m20], 1), np.stack([m01, b, m12], 1), np.stack([m20, m12, c], 1), np.stack([m01, m12, m20], 1)])
    return new, np.tile(cutmask, 4), uniq


def mid(x, ed):
    return 0.5 * (x[ed[:, 0]] + x[ed[:, 1]])


def subdivide(v: Shape, cutmask, frames, level):
    tris, cm = v.tris.copy(), cutmask.copy()
    rest, op = v.rest_local.copy(), v.opening.copy()
    op[:, 2, 3] = 0  # weld bits: not meaningful once blended
    fs = [(f.drawn_local.copy(), f.skin.copy()) for f in frames]
    for _ in range(level):
        tris, cm, ed = split_once(tris, cm)
        rest = np.concatenate([rest, mid(rest, ed)])
        op = np.concatenate([op, mid(op, ed)])
        fs = [(np.concatenate([d, mid(d, ed)]), np.concatenate([s, mid(s, ed)])) for d, s in fs]
    sh = Shape(v.name, len(rest), v.stride, rest, tris, op)
    sh.frames = [Frame(f.dt, d, s, f.shafts, f.nc) for f, (d, s) in zip(frames, fs)]
    return sh, cm


def score(sh, fr, now, rw, t, level):
    a1, a0 = cut.area(now, t), cut.area(rw, t)
    k = 4 ** level
    plane = (a1 > 0.2 / k) & (a1 > 4 * a0)
    reg = sim_region(sh)
    tt = t[reg[t].any(1)]
    import sim
    return {"plane_area": float(a1[plane].sum()), "folds": sim.folds(now, rw, tt), "fold_area": fold_area(now, rw, tt)}


def sim_region(sh):
    return sh.opening[:, 2, 2] > 0


def fold_area(now, rw, t):
    """the area of triangles in creases: a scale-free measure (a finer mesh has more, smaller folds)"""
    import sim
    pr = sim.adjacent_pairs(t)
    nr, nn = sim.normals(rw, t), sim.normals(now, t)
    f = (np.einsum("ni,ni->n", nr[pr[:, 0]], nr[pr[:, 1]]) > 0.5) & (np.einsum("ni,ni->n", nn[pr[:, 0]], nn[pr[:, 1]]) < -0.5)
    ids = np.unique(pr[f].ravel())
    return float(cut.area(now, t[ids]).sum()) if len(ids) else 0.0


def write_obj(path, p, t):
    with open(path, "w") as f:
        for q in p:
            f.write(f"v {q[0]:.4f} {q[1]:.4f} {q[2]:.4f}\n")
        for a, b, c in t + 1:
            f.write(f"f {a} {b} {c}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=["ring_only", "w2_0.5_2.5"])
    ap.add_argument("--frames", type=int, nargs="+", default=[25, 75, 125])
    ap.add_argument("--export", type=int, default=None)
    a = ap.parse_args()
    S = load(Path("C:/OCM/capture/seq"))
    v, body = S["3BA_Vagina"], S["3BA"]
    pocket = split.pocket_mask(v, body)
    cm = cut.bridging(v, 1.0) & ~pocket[v.tris].any(1)
    need = sorted(set(a.frames) | ({a.export} if a.export is not None else set()))
    frames = [v.frames[i] for i in need]
    out = Path("E:/bottled shaders/build/softbody-sim/subdiv")
    out.mkdir(parents=True, exist_ok=True)
    for lv in a.levels:
        sh, c = subdivide(v, cm, frames, lv)
        t = sh.tris[~c]
        print(f"level {lv}: {sh.count} vertices, {len(sh.tris)} triangles")
        for m in a.methods:
            acc = {}
            for fi in a.frames:
                fr = sh.frames[need.index(fi)]
                rw = fr.world(sh.rest_local)
                sc = score(sh, fr, methods.METHODS[m](sh, fr, rw), rw, t, lv)
                for k, x in sc.items():
                    acc[k] = acc.get(k, 0) + x / len(a.frames)
            print(f"   {m:12} " + " ".join(f"{k} {x:.2f}" for k, x in acc.items()))
            if a.export is not None:
                fr = sh.frames[need.index(a.export)]
                rw = fr.world(sh.rest_local)
                write_obj(out / f"L{lv}_{m}.obj", methods.METHODS[m](sh, fr, rw), t)
    if a.export is not None:
        fr = v.frames[a.export]
        rw = fr.world(v.rest_local)
        c0 = rw[v.opening[:, 2, 2] > 0].mean(0)
        sh0 = fr.shafts[0]
        ax = sh0[-1].b - sh0[0].a
        ax /= np.linalg.norm(ax)
        (out / "cam.txt").write_text(" ".join(map(str, list(c0) + list(ax))))
        print("exported", out)


if __name__ == "__main__":
    main()
