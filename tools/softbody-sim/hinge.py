"""The outer slit as real anatomy moves: the outer lips (body skin round the slit) and the inner lips (3BA_Vagina's vulva) turn as pads
about a hinge line along the slit, Bh out from it on each side, far enough that their inner edge clears the shaft (or the taper past it);
the canal tube opens round and stretches along the shaft (combo). Exports body, vagina and shaft for a view from outside.

  python tools/softbody-sim/hinge.py [--frame 75] [--bh 2.5] [--out build/softbody-sim/hinge]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import combo  # noqa: E402
import methods  # noqa: E402
import sim  # noqa: E402
import subdiv  # noqa: E402
from capture import load  # noqa: E402
from methods import _smoothstep  # noqa: E402
from capture import Capsule as sim_cap  # noqa: E402


def half_width(A, H, a0, R):
    """W: how far each side must clear the slit's line at the vertex's place along it, the shaft's circle and the taper past it"""
    pa = A[:, 3] - a0
    D = np.where(pa >= 0, np.maximum(H[:, 0] - a0, R + 0.25), np.maximum(H[:, 1] + a0, R + 0.25))
    x = np.abs(pa)
    xt = R * R / D
    ht = R * np.sqrt(np.maximum(1 - R * R / (D * D), 0))
    # past the shaft the slit closes within 1 + 0.3 R, not over the whole reach: the long straight taper left a see-through wedge at
    # each end (nothing behind it to show), where the lips should close on the shaft
    Lc = np.minimum(D - xt, 1.0 + 0.3 * R)
    f = np.clip(1 - (x - xt) / np.maximum(Lc, 1e-3), 0, 1)
    return np.where(x <= xt, np.sqrt(np.maximum(R * R - pa * pa, 0)), ht * f * f)


def to_view(fr, gw, pw):
    """a world result into the shape's own space as the game draws it: the drawn vertices plus each vertex's move off the game's result,
    turned back through its own skin rows. The captured rows put through the rest mesh crumple it (LBS blends of posed bones, ~2300
    folds over 120 deg); the drawn mesh is smooth (~80), so judge the outside here"""
    inv = np.linalg.inv(fr.skin[:, :, :3])
    return fr.drawn_local + np.einsum("nij,nj->ni", inv, pw - gw)


def hinge(shape, fr, rw, out_dir, bh=2.5, bend=0.4, lift=1.0, smooth=True, tuck=0.0):
    """each side turned about the hinge (along the slit, bh across from its line, at the skin's depth) by the angle that puts its inner edge
    W out: cos = 1 - W / bh. bend: the fraction of bh over which the turn fades in toward the hinge (a soft crease, not a fold). lift
    scales the turn's outward part (1: a rigid pad; 0: the edge slides straight across)"""
    if shape.opening is None:
        return rw
    A, B, H, sa, sb, a0, b0, R, gate = methods._section(shape, fr, rw)
    nrm = np.cross(sa, sb)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    nrm *= np.sign(np.einsum("ni,ni->n", nrm, out_dir))[:, None]
    cr = rw - sa * A[:, 3:4] - sb * B[:, 3:4]
    W = half_width(A, H, a0, R)
    s = np.where(B[:, 3] >= 0, 1.0, -1.0)
    if smooth:
        # pushed aside, no hinge line: across u -> sqrt(u^2 + W^2 g), g fading from 1 at the edge to 0 bh past it. Monotone in u, so
        # neighbours keep their order and nothing creases; the move bulges outward by lift x 0.35 of itself (the lips roll out a little)
        u = np.abs(B[:, 3])
        g = (1 - _smoothstep(0, W + bh, u)) * np.clip(gate, 0, 1)
        du = np.sqrt(u * u + W * W * g) - u
        # tuck: the edges nearest the slit's line go in (along the shaft, into the body) by tuck x their move, so the triangles across the
        # slit, with no cut, lie behind the shaft's face, not as slivers over it (spec.py)
        near = 1 - _smoothstep(0, 0.6 * W + 0.3, u)
        return rw + sb * (s * du)[:, None] + nrm * ((0.35 * lift - tuck * near) * du)[:, None]
    th = np.arccos(np.clip(1 - W / bh, -1, 1))
    u = np.abs(B[:, 3])
    fade = 1 - _smoothstep(bh * (1 - bend), bh, u)
    th = th * fade * np.clip(gate, 0, 1)
    br = B[:, 3] - s * bh  # across, from the hinge
    nr = np.einsum("ni,ni->n", rw - cr, nrm)
    ang = -s * th
    c, si = np.cos(ang), np.sin(ang)
    b2 = c * br - si * nr
    n2 = si * br + c * nr
    db, dn = b2 - br, (n2 - nr) * lift
    return rw + sb * db[:, None] + nrm * dn[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=75)
    ap.add_argument("--bh", type=float, nargs="+", default=[2.0, 3.0])
    ap.add_argument("--lift", type=float, default=1.0)
    ap.add_argument("--out", default="E:/bottled shaders/build/softbody-sim/hinge")
    a = ap.parse_args()
    S = load(Path("C:/OCM/capture/seq"))
    body, v = S["3BA"], S["3BA_Vagina"]
    fi = a.frame
    fb, fv = body.frames[fi], v.frames[fi]
    rb, rv = fb.world(body.rest_local), fv.world(v.rest_local)
    # outward: the body's skin normals round the opening, on average
    nb = sim.normals(rb, body.tris)
    reg = body.opening[:, 2, 2] > 0
    cen = rb[reg].mean(0)
    tri_c = rb[body.tris].mean(1)
    near = np.linalg.norm(tri_c - cen, axis=1) < 4
    out_dir = nb[near].mean(0)
    out_dir /= np.linalg.norm(out_dir)
    pk = v.tube[:, 0, 3] >= 0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.obj"):
        f.unlink()
    keep_b = np.linalg.norm(rb - cen, axis=1) < 14
    def crop(p, t, keep):
        idx = np.full(len(p), -1)
        sel = np.nonzero(keep)[0]
        idx[sel] = np.arange(len(sel))
        tt = t[keep[t].all(1)]
        return p[sel], idx[tt]
    gbw, gvw = methods.game(body, fb, rb), methods.game(v, fv, rv)
    subdiv.write_obj(out / "body_game.obj", *crop(fb.drawn_local, body.tris, keep_b))
    subdiv.write_obj(out / "vag_game.obj", fv.drawn_local, v.tris)
    combo.stretch = combo.stretch_anchor
    tube = combo.combo(v, fv, rv, pk, soft=0)
    for bh in a.bh:
        hb = hinge(body, fb, rb, np.tile(out_dir, (body.count, 1)), bh, lift=a.lift)
        # the body: the hinge where the opening reaches, the game's own result (jiggle, cage) elsewhere
        gb = methods.game(body, fb, rb)
        wb = np.clip(methods._section(body, fb, rb)[-1], 0, 1)[:, None]
        pb_ = gb * (1 - wb) + hb * wb
        hv = hinge(v, fv, rv, np.tile(out_dir, (v.count, 1)), bh, lift=a.lift)
        gv = methods.game(v, fv, rv)
        wv = np.clip(methods._section(v, fv, rv)[-1], 0, 1)[:, None]
        pv = np.where(pk[:, None], tube, gv * (1 - wv) + hv * wv)
        subdiv.write_obj(out / f"body_h{bh}.obj", *crop(to_view(fb, gbw, pb_), body.tris, keep_b))
        subdiv.write_obj(out / f"vag_h{bh}.obj", to_view(fv, gvw, pv), v.tris)
    # the shaft and camera through one vulva vertex's rows (rigid enough over the few units that matter)
    # one vertex's rows put the shaft off the opening; fit one rigid move (Kabsch, with scale) from the vulva's world points back to the
    # drawn ones, over the skin within 6 units of the opening
    sel = np.linalg.norm(rb - cen, axis=1) < 6
    X, Y = gbw[sel], fb.drawn_local[sel]
    xm, ym = X.mean(0), Y.mean(0)
    U, Sg, Vt = np.linalg.svd((Y - ym).T @ (X - xm))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    Rk = U @ D @ Vt
    sk = (Sg * np.diag(D)).sum() / ((X - xm) ** 2).sum()
    print("fit residual", np.sqrt((((X - xm) @ Rk.T * sk + ym - Y) ** 2).sum(1).mean()).round(3), "scale", round(sk, 3))
    tv = lambda q: (q - xm) @ Rk.T * sk + ym
    Mi = Rk
    chains = [[sim_cap(tv(c.a), tv(c.b), c.ra, c.rb) for c in ch] for ch in fb.shafts]
    sim.capsule_obj(out / "shaft.obj", chains)
    cen = fb.drawn_local[reg].mean(0)
    out_dir = Mi @ out_dir
    out_dir /= np.linalg.norm(out_dir)
    eye = cen + out_dir * 22
    (out / "cam.txt").write_text(" ".join(map(str, list(cen) + list(out_dir))))
    print("centre", cen.round(2), "out", out_dir.round(2))


if __name__ == "__main__":
    main()
