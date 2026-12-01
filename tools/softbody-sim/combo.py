"""The canal tube (pocket piece) opened round with the plain ring and stretched lengthwise so its deep end rides ahead of the tip;
the outer slit cut and its walls wrapped to their own sides (w2). Exports for Blender.

  python tools/softbody-sim/combo.py [--frame 75] [--margin 0.5]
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
import subdiv  # noqa: E402
from capture import load  # noqa: E402
from methods import _smoothstep  # noqa: E402


def stretch(v, fr, rw, pocket, margin=0.5):
    """the tube lengthwise along the shaft: depth s along the shaft's axis from the tube's mouth (s0, its shallowest) to its deep end
    (s1) scaled so the deep end sits margin past the tip, when the tip goes past it. The mouth stays put"""
    sh = fr.shafts[0]
    base, tip = sh[0].a, sh[-1].b
    ax = (tip - base) / np.linalg.norm(tip - base)
    s = (rw - base) @ ax
    if not pocket.any():
        return rw
    s0, s1 = s[pocket].min(), s[pocket].max()
    st = (tip - base) @ ax + margin
    if st <= s1 or s1 - s0 < 1e-3:
        return rw
    k = (st - s0) / (s1 - s0)
    ds = np.where(pocket, np.clip(s - s0, 0, None) * (k - 1), 0.0)
    return rw + ax * ds[:, None]


def combo(v, fr, rw, pocket, do_stretch=True, margin=0.5, soft=6):
    rs = stretch(v, fr, rw, pocket, margin) if do_stretch else rw
    tube = methods.METHODS["ring_only"](v, fr, rs)
    # ring_only blends onto the game's result by the gate; where the gate is 0 the stretch must still show
    A, B, H, sa, sb, a0, b0, R, gate = methods._section(v, fr, rs)
    w0 = np.clip(gate, 0, 1) ** 0.35
    tube = tube + (rs - rw) * (1 - w0)[:, None]
    slit = methods.METHODS["w2_0.5_2.5"](v, fr, rw)
    w = pocket.astype(float)
    e = np.concatenate([v.tris[:, [0, 1]], v.tris[:, [1, 2]], v.tris[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    deg = np.maximum(np.bincount(e[:, 0], minlength=len(w)), 1)
    for _ in range(soft):
        acc = np.zeros_like(w)
        np.add.at(acc, e[:, 0], w[e[:, 1]])
        w = 0.5 * w + 0.5 * acc / deg
    return w[:, None] * tube + (1 - w[:, None]) * slit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=75)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--level", type=int, default=0)
    a = ap.parse_args()
    S = load(Path("C:/OCM/capture/seq"))
    v, body = S["3BA_Vagina"], S["3BA"]
    pocket0 = split.pocket_mask(v, body)
    cm = cut.bridging(v, 1.0) & ~pocket0[v.tris].any(1)
    sh, c = subdiv.subdivide(v, cm, [v.frames[a.frame]], a.level)
    # pocket per (new) vertex: its parents'
    pocket = np.zeros(sh.count, bool)
    pocket[: v.count] = pocket0
    if a.level:
        # a new vertex is the tube's when it lies within 0.05 of some tube vertex's line: approximate by nearest original vertex
        from scipy.spatial import cKDTree
        _, i = cKDTree(v.rest_local).query(sh.rest_local[v.count:])
        pocket[v.count:] = pocket0[i]
    fr = sh.frames[0]
    rw = fr.world(sh.rest_local)
    out = Path("E:/bottled shaders/build/softbody-sim/combo")
    out.mkdir(parents=True, exist_ok=True)
    t = sh.tris[~c]
    for name, now in (("game", methods.METHODS["game"](sh, fr, rw)), ("nostretch", combo(sh, fr, rw, pocket, False)), ("combo", combo(sh, fr, rw, pocket, True, a.margin))):
        subdiv.write_obj(out / f"L{a.level}_{name}.obj", now, t)
        print(name, {k: round(x, 2) for k, x in subdiv.score(sh, fr, now, rw, t, a.level).items()})
    base, tip = fr.shafts[0][0].a, fr.shafts[0][-1].b
    ax = (tip - base) / np.linalg.norm(tip - base)
    s = (rw - base) @ ax
    print(f"tube depth {s[pocket].min():.2f}..{s[pocket].max():.2f}, tip {(tip - base) @ ax:.2f}")
    c0 = rw[sh.opening[:, 2, 2] > 0].mean(0)
    (out / "cam.txt").write_text(" ".join(map(str, list(c0) + list(ax))))


if __name__ == "__main__":
    main()


def _chain(fr):
    """the shaft's centre line as a polyline (capsule ends) with arclengths"""
    pts = [fr.shafts[0][0].a] + [c.b for c in fr.shafts[0]]
    P = np.array(pts)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    return P, L


def _project(P, L, x):
    """each point's arclength along the polyline and its offset from it"""
    best = np.full(len(x), np.inf)
    u = np.zeros(len(x))
    foot = np.zeros_like(x)
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        ab = b - a
        l2 = max(ab @ ab, 1e-9)
        t = np.clip(((x - a) @ ab) / l2, 0, 1)
        q = a + t[:, None] * ab
        d = np.linalg.norm(x - q, axis=1)
        m = d < best
        best[m], u[m], foot[m] = d[m], L[i] + t[m] * np.sqrt(l2), q[m]
    return u, x - foot


def _at(P, L, u):
    """the point and tangent at arclength u (past the tip: straight on)"""
    i = np.clip(np.searchsorted(L, u) - 1, 0, len(P) - 2)
    seg = P[i + 1] - P[i]
    sl = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
    tan = seg / sl[:, None]
    return P[i] + tan * (u - L[i])[:, None], tan


def stretch_curve(v, fr, rw, pocket, margin=0.5):
    """the tube stretched along the shaft's own curve: arclength from the tube's mouth scaled so its deep end sits margin past the tip,
    each vertex keeping its offset from the centre line (turned with the line's tangent)"""
    P, L = _chain(fr)
    u, off = _project(P, L, rw)
    if not pocket.any():
        return rw
    u0, u1 = u[pocket].min(), u[pocket].max()
    ut = L[-1] + margin
    if ut <= u1 or u1 - u0 < 1e-3:
        return rw
    k = (ut - u0) / (u1 - u0)
    un = np.where(pocket, u0 + np.clip(u - u0, 0, None) * k, u)
    p0, t0 = _at(P, L, u)
    p1, t1 = _at(P, L, un)
    # turn the offset from the old tangent to the new (Rodrigues, small angles fine)
    c = np.cross(t0, t1)
    d = np.einsum("ni,ni->n", t0, t1)[:, None]
    off2 = off * d + np.cross(c, off) + c * (np.einsum("ni,ni->n", c, off)[:, None]) / (1 + np.maximum(d, -0.99))
    return np.where(pocket[:, None], p1 + off2, rw)


_straight = stretch


def stretch_anchor(v, fr, rw, pocket, margin=0.5):
    """stretch_curve, but held from the deepest point where the tube meets the vulva (its join runs along the canal, not round one
    ring): everything shallower stays, the rest scales from there to margin past the tip"""
    P, L = _chain(fr)
    u, off = _project(P, L, rw)
    if not pocket.any():
        return rw
    t = v.tris
    pk = pocket[t].sum(1)
    mixed = (pk > 0) & (pk < 3)
    jv = np.unique(t[mixed])
    uj = u[jv].max() if len(jv) else u[pocket].min()
    u1 = u[pocket].max()
    ut = L[-1] + margin
    if ut <= u1 or u1 - uj < 1e-3:
        return rw
    k = (ut - uj) / (u1 - uj)
    un = np.where(pocket & (u > uj), uj + (u - uj) * k, u)
    p0, t0 = _at(P, L, u)
    p1, t1 = _at(P, L, un)
    c = np.cross(t0, t1)
    d = np.einsum("ni,ni->n", t0, t1)[:, None]
    off2 = off * d + np.cross(c, off) + c * (np.einsum("ni,ni->n", c, off)[:, None]) / (1 + np.maximum(d, -0.99))
    return np.where((pocket & (u > uj))[:, None], p1 + off2, rw)
