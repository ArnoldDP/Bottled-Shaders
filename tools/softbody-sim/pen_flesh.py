"""Contact-driven opening, offline: the vagina mesh as skin on springs that the shaft pushes open, instead of a formula.

Per frame, warm from the last frame's solution carried along by the skinning:
  - shape memory: a weak pull back to the skinned rest (the tissue's own shape)
  - edge springs: each edge toward its rest length (skin stretches, it doesn't tear or crumple)
  - contact: out of the shaft's capsules (it has volume; skin can't be inside it)
  - friction: skin touching the shaft carries part of the shaft's slide along its axis (the entrance drawn in and out)
  - weld: the open edge pinned to the body vertex it is stitched to (no seam)

The realistic target for the exterior when aroused and penetrated:
  - the entrance stretched round the shaft and sealed to it (no gap, no skin inside)
  - the labia minora wrapping the shaft as a sleeve, drawn in and out a little with each stroke (a fraction of it)
  - the strain spread over the vestibule and labia: nothing over ~2x its rest length, nothing flipped or folded back
  - the labia majora and the body around barely moved; the seam closed

python pen_flesh.py capture_dir [--every N] [--set name=value ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from capture import load  # noqa: E402
from flesh import edges_of  # noqa: E402
import sim  # noqa: E402

P = dict(memory=0.04, spring=0.6, iters=24, friction=0.35, gap=0.03, rad_scale=1.0)


def capsules(f):
    return [c for ch in f.shafts for c in ch]


def nearest(x, caps, scale):
    """per point: its distance outside the nearest capsule (negative inside), the outward direction, the axial
    direction there"""
    best = np.full(len(x), 1e9)
    out = np.zeros_like(x)
    ax = np.zeros_like(x)
    for c in caps:
        ab = c.b - c.a
        L2 = max(float(ab @ ab), 1e-9)
        t = np.clip(((x - c.a) @ ab) / L2, 0, 1)
        q = c.a + t[:, None] * ab
        r = (abs(c.ra) + (abs(c.rb) - abs(c.ra)) * t) * scale
        dv = x - q
        dl = np.linalg.norm(dv, axis=1)
        d = dl - r
        b = d < best
        best = np.where(b, d, best)
        out[b] = dv[b] / np.maximum(dl[b, None], 1e-9)
        ax[b] = ab / np.sqrt(L2)
    return best, out, ax


def shaft_motion(f0, f1, x):
    """per point: how far the shaft slid along itself past this point between two frames (its nearest capsule's
    movement, along the capsule)"""
    c0, c1 = capsules(f0), capsules(f1)
    if len(c0) != len(c1) or not c1:
        return np.zeros_like(x)
    _, _, ax = nearest(x, c1, 1.0)
    mv = np.zeros_like(x)
    best = np.full(len(x), 1e9)
    for a, b in zip(c0, c1):
        ab = b.b - b.a
        t = np.clip(((x - b.a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
        q1 = b.a + t[:, None] * ab
        q0 = a.a + t[:, None] * (a.b - a.a)
        d = np.linalg.norm(x - q1, axis=1)
        m = d < best
        best = np.where(m, d, best)
        mv[m] = (q1 - q0)[m]
    return ax * np.einsum("ni,ni->n", mv, ax)[:, None]


def solve(sh, body, p, frames):
    E, _ = edges_of(sh.tris)
    rest_len = np.linalg.norm(sh.rest_local[E[:, 0]] - sh.rest_local[E[:, 1]], axis=1)
    deg = np.bincount(E.ravel(), minlength=sh.count).astype(float)
    weld = sh.weld
    on = weld >= 0
    x = prev_rw = prev_f = None
    tn = None
    if getattr(sh, "tube", None) is not None and p.get("orient", 1):
        tn = sh.tube[:, 0, :3].copy()
        tn[sh.tube[:, 0, 3] < 0] = 0
    for fi in frames:
        f = sh.frames[fi]
        rw = f.world(sh.rest_local)
        bw = body.frames[fi].world(body.frames[fi].drawn_local) if body is not None else None
        caps = capsules(f)
        # each edge's shape as bound (the tissue's own), turned by the skinning at its ends: the bones' pose places it, the
        # animation spreading the bones apart doesn't stretch it
        eb = sh.rest_local[E[:, 1]] - sh.rest_local[E[:, 0]]
        bindv = 0.5 * (np.einsum("nij,nj->ni", f.skin[E[:, 0], :, :3], eb) + np.einsum("nij,nj->ni", f.skin[E[:, 1], :, :3], eb))
        if x is None:
            x = f.world(f.drawn_local) if p.get("warm_game", 1) else rw.copy()
        else:
            x = x + (rw - prev_rw)
            if caps:
                d, _, _ = nearest(x, caps, p["rad_scale"])
                touch = np.clip(1 - d / 0.3, 0, 1)[:, None]
                x = x + shaft_motion(prev_f, f, x) * touch * p["friction"]
        for _ in range(int(p["iters"])):
            x += p["memory"] * (rw - x)
            dv = x[E[:, 1]] - x[E[:, 0]]
            l = np.maximum(np.linalg.norm(dv, axis=1), 1e-9)
            if p.get("vec", 1):
                # toward each edge's skinned rest vector: the local shape kept, a push spread smoothly round it
                tv = (rw[E[:, 1]] - rw[E[:, 0]]) if not p.get("bind", 1) else bindv
                corr = (dv - tv) * (0.5 * p["spring"])
            else:
                corr = dv * ((l - rest_len) / l * 0.5 * p["spring"])[:, None]
            acc = np.zeros_like(x)
            np.add.at(acc, E[:, 0], corr)
            np.add.at(acc, E[:, 1], -corr)
            x += acc / np.maximum(deg, 1)[:, None] * 2
            if caps:
                d, o, _ = nearest(x, caps, p["rad_scale"])
                if tn is not None:
                    # a wall pushed out on its own side of the shaft: the canal's rest normal (into the body) says which
                    flip = np.einsum("ni,ni->n", o, f.rot(tn)) < -0.2
                    o[flip] *= -1
                    d[flip] = -d[flip] - 2 * 1.5
                ins = d < p["gap"]
                x[ins] -= o[ins] * (d[ins] - p["gap"])[:, None]
            if bw is not None and on.any():
                x[on] = bw[weld[on]]
        prev_rw, prev_f = rw, f
        yield fi, rw, x.copy(), bw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    p = dict(P)
    for kv in a.set:
        k, v = kv.split("=")
        p[k] = float(v)
    shapes = load(Path(a.dir))
    sh, body = shapes["3BA_Vagina"], shapes.get("3BA")
    n = len(sh.frames)
    for fi, rw, x, bw in solve(sh, body, p, range(n)):
        if fi % a.every:
            continue
        f = sh.frames[fi]
        caps = capsules(f)
        for tag, now in (("game", f.world(f.drawn_local)), ("ours", x)):
            m = sim.metrics(sh, f, rw, now)
            d = nearest(now, caps, 1.0)[0] if caps else np.zeros(1)
            on = sh.weld >= 0
            wg = np.linalg.norm(now[on] - bw[sh.weld[on]], axis=1).max() if bw is not None and on.any() else 0
            T = sh.tris[sim.region(sh)[sh.tris].any(1)]
            er = sim.edge_ratio(now, rw, T)
            ext = (sh.tube[T, 0, 3] < 0).all(1) if getattr(sh, "tube", None) is not None else np.ones(len(T), bool)
            nr, nn = sim.normals(rw, T), sim.normals(now, T)
            fx = int(((np.einsum("ni,ni->n", nr, nn) < 0) & ext).sum())
            # against the preset's own shape (the tissue at rest, as bound): strain past 2x, and faces turned over from
            # their bound normal carried by the skinning
            sc = np.cbrt(np.abs(np.linalg.det(f.skin[0, :, :3])))
            eb = sim.edge_ratio(now, sh.rest_local * sc, T)
            bn = np.einsum("nij,nj->ni", f.skin[T[:, 0], :, :3], sim.normals(sh.rest_local, T))
            bflip = int((np.einsum("ni,ni->n", bn, nn) < 0).sum())
            print(f"f{fi:04d} {tag}  flipped {m['flipped']:4d} stretched {m['stretched']:4d} folds {m['folds']:4d} crossed {m['crossed']:3d}"
                  f"  weld {wg:.2f}  inside {int((d < -0.05).sum()):4d}  edge x2+ {int((er > 2).sum()):4d}  || vs preset: flipped {bflip:4d} x2+ {int((eb > 2).sum()):4d} x3+ {int((eb > 3).sum()):4d} of {len(T)}")


if __name__ == "__main__":
    main()
