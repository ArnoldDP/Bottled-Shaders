"""The canal tube opened from its own middle: per vertex, its direction from the tube's centre line (the tube's vertices at its depth,
averaged) in the slit's cross-section; the tube slid onto the shaft (its middle to the shaft's) and each point pushed out to the
shaft's circle along that direction, the ring's falloff past it. The plain ring pushed from the shaft's middle, ~0.8 off the tube's, so
one end of the oval crowded into a flat sheet.

  python tools/softbody-sim/tube.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cut  # noqa: E402
import methods  # noqa: E402
import split  # noqa: E402
from capture import load  # noqa: E402
from methods import _smoothstep  # noqa: E402


def tube_centre(v, pocket, bins=0.5):
    """the tube's middle in rest (A.w, B.w) per vertex: the mean of the tube's vertices at its depth (along the slit plane's normal)"""
    O = v.opening
    n = np.cross(O[:, 0, :3], O[:, 1, :3])
    dep = np.einsum("ni,ni->n", v.rest_local, n)
    k = np.floor(dep / bins).astype(int)
    ca = np.zeros(len(dep))
    cb = np.zeros(len(dep))
    for b in np.unique(k[pocket]):
        m = pocket & (np.abs(k - b) <= 1)
        sel = pocket & (k == b)
        ca[sel] = O[m, 0, 3].mean()
        cb[sel] = O[m, 1, 3].mean()
    return ca, cb


def tube_push(v, fr, rw, pocket, centre, Lk=2.5, slide=1.0, aspect=False):
    A, B, H, sa, sb, a0, b0, R, gate = methods._section(v, fr, rw)
    ca, cb = centre
    u, w = A[:, 3] - ca, B[:, 3] - cb
    if aspect:  # the oval's own half lengths, so its ends land on the circle together with its sides
        hu = np.maximum(np.abs(u)[pocket].max(), 1e-3)
        hw = np.maximum(np.abs(w)[pocket].max(), 1e-3)
        u2, w2 = u / hu, w / hw
    else:
        u2, w2 = u, w
    r = np.hypot(u2, w2)
    dirn = np.stack([u2, w2], 1) / np.maximum(r, 1e-5)[:, None]
    rr = np.hypot(u, w)
    L = np.maximum(3.0, Lk * R)
    f = 1 - _smoothstep(R, L, rr)
    target_r = np.maximum(rr, R) * f + rr * (1 - f)
    # the new point: around the shaft's middle (slid by `slide`) along dirn
    cnew_a = ca + (a0 - ca) * slide * f
    cnew_b = cb + (b0 - cb) * slide * f
    na = cnew_a + dirn[:, 0] * target_r
    nb = cnew_b + dirn[:, 1] * target_r
    da, db = na - A[:, 3], nb - B[:, 3]
    p = rw + sa * (da * gate)[:, None] + sb * (db * gate)[:, None]
    return p


def main():
    S = load(Path("C:/OCM/capture/seq"))
    v, body = S["3BA_Vagina"], S["3BA"]
    pocket = split.pocket_mask(v, body)
    centre = tube_centre(v, pocket)
    tt = v.tris[pocket[v.tris].all(1)]
    for name, kw in (("ring_only", None), ("from_centre", {}), ("no_slide", {"slide": 0.0}), ("aspect", {"aspect": True}), ("aspect_wide", {"aspect": True, "Lk": 4.0})):
        acc = {}
        for fi in (25, 75, 125):
            fr = v.frames[fi]
            rw = fr.world(v.rest_local)
            now = methods.METHODS["ring_only"](v, fr, rw) if kw is None else tube_push(v, fr, rw, pocket, centre, **kw)
            sc = cut.score(v, fr, now, rw, tt)
            for k, x in sc.items():
                acc[k] = acc.get(k, 0) + x / 3
        print(f"tube {name:12} | " + " ".join(f"{k} {x:.1f}" for k, x in acc.items()))


if __name__ == "__main__":
    main()


def vertex_normals(p, t):
    n = np.zeros_like(p)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def tube_normal(v, fr, rw, pocket, centre, Lk=2.5, near=1.0, tris=None, fallback="radial"):
    """the ring, its direction near the shaft's middle taken from the wall's own facing (rest normal, away from the canal's inside,
    into the cross-section): a wall lying across the middle goes the way it faces, not the way a hair's offset from the middle points.
    near: over what fraction of R the facing takes over"""
    A, B, H, sa, sb, a0, b0, R, gate = methods._section(v, fr, rw)
    pa, pb = A[:, 3] - a0, B[:, 3] - b0
    t = v.tris if tris is None else tris
    n = vertex_normals(rw, t)
    na, nb = np.einsum("ni,ni->n", n, sa), np.einsum("ni,ni->n", n, sb)
    # outward = away from the tube's middle: flip the whole set to agree with that on average over the tube
    ca, cb = centre
    out = (na * (A[:, 3] - ca) + nb * (B[:, 3] - cb))[pocket].sum()
    if out < 0:
        na, nb = -na, -nb
    nl = np.maximum(np.hypot(na, nb), 1e-6)
    na, nb = na / nl, nb / nl
    r = np.hypot(pa, pb)
    ra, rb = pa / np.maximum(r, 1e-6), pb / np.maximum(r, 1e-6)
    # where the wall faces along the shaft (the mouth) its facing gives no direction across: fall back on another
    flat = 1 - _smoothstep(0.2, 0.6, nl)
    if fallback == "centre":  # away from the tube's own middle
        fa, fb = A[:, 3] - ca, B[:, 3] - cb
    elif fallback == "side":  # to the vertex's side of the slit, leaned as the sided ring
        fa, fb = pa, pb + np.where(B[:, 3] >= 0, 1.0, -1.0) * 0.6 * R * (1 - _smoothstep(0, R, r))
    else:
        fa, fb = pa, pb
    fl = np.maximum(np.hypot(fa, fb), 1e-6)
    ra, rb = (1 - flat) * ra + flat * fa / fl, (1 - flat) * rb + flat * fb / fl
    w = (1 - _smoothstep(0, near * R, r)) * (1 - flat)
    da_, db_ = w * na + (1 - w) * ra, w * nb + (1 - w) * rb
    dl = np.maximum(np.hypot(da_, db_), 1e-6)
    da_, db_ = da_ / dl, db_ / dl
    L = np.maximum(3.0, Lk * R)
    rq = np.sqrt(r * r + R * R * (1 - _smoothstep(R, L, r)))
    da, db = a0 + da_ * rq - A[:, 3], b0 + db_ * rq - B[:, 3]
    # far out (f -> 0) the vertex stays: blend the displacement by the falloff so the far tube is untouched
    f = 1 - _smoothstep(R, L, r)
    da, db = da * np.maximum(f, w), db * np.maximum(f, w)
    return rw + sa * (da * gate)[:, None] + sb * (db * gate)[:, None]
