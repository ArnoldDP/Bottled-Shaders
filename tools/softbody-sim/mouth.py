"""Variants for the canal tube's mouth (the slab): scores the axis-facing stretched triangles, folds, and exports frame 75 of each."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import combo  # noqa: E402
import cut  # noqa: E402
import methods  # noqa: E402
import sim  # noqa: E402
import split  # noqa: E402
import subdiv  # noqa: E402
import tube  # noqa: E402
from capture import load  # noqa: E402

S = load(Path("C:/OCM/capture/seq"))
v, b = S["3BA_Vagina"], S["3BA"]
pocket = split.pocket_mask(v, b)
cm = cut.bridging(v, 1.0) & ~pocket[v.tris].any(1)
cen = tube.tube_centre(v, pocket)
t = v.tris[~cm]
out = Path("E:/bottled shaders/build/softbody-sim/combo")
_orig = methods.METHODS["ring_only"]


def with_tube(kw):
    def f(s, fr, r, bb=None):
        g = methods.game(s, fr, r)
        p = tube.tube_normal(s, fr, r, pocket, cen, tris=s.tris, **kw)
        w = np.clip(methods._section(s, fr, r)[-1], 0, 1) ** 0.35
        return g + (p - g) * w[:, None]
    return f


def run(name, kw):
    methods.METHODS["ring_only"] = with_tube(kw) if kw is not None else _orig
    acc = np.zeros(4)
    for fi in (25, 75, 125):
        fr = v.frames[fi]
        rw = fr.world(v.rest_local)
        now = combo.combo(v, fr, rw, pocket)
        sh = fr.shafts[0]
        ax = sh[-1].b - sh[0].a
        ax /= np.linalg.norm(ax)
        n = sim.normals(now, t)
        a = cut.area(now, t)
        sel = (np.abs(n @ ax) > 0.8) & (a > 0.15)
        sc = subdiv.score(v, fr, now, rw, t, 0)
        acc += np.array([sel.sum(), a[sel].sum(), sc["folds"], sc["fold_area"]]) / 3
        if fi == 75:
            subdiv.write_obj(out / f"L0_{name}.obj", now, t)
    print(f"{name:12} slab tris {acc[0]:.1f} slab area {acc[1]:.2f} folds {acc[2]:.1f} fold area {acc[3]:.2f}")


if __name__ == "__main__":
    for name, kw in (("ring", None), ("nrm_radial", {}), ("nrm_centre", {"fallback": "centre"}), ("nrm_side", {"fallback": "side"})):
        run(name, kw)
