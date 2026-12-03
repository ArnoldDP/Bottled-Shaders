"""Each flesh region's size in a capture, as Cage.cpp BuildFlesh measures it (regionShape): how far it stands out from its rim.

python region_size.py [capture folder (the one holding 3BA)]

And the scale the bone springs take from it (SoftBody.cpp JigSize: against 3BA as shipped, clamped 0.4-2.5).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import gpu_flesh as G  # noqa: E402
from capture import load_shape  # noqa: E402
from flesh import weights  # noqa: E402

REF = [4.15, 4.15, 3.97, 3.97, 1.08]
NAMES = ["L breast", "R breast", "L butt", "R butt", "belly"]


def sizes(root: Path):
    s = load_shape(root / "3BA")
    w, ix = weights(root / "3BA", s.count)
    fl = G.build(s, w, ix, G.P)
    p = s.rest_local
    fn = np.cross(p[s.tris[:, 1]] - p[s.tris[:, 0]], p[s.tris[:, 2]] - p[s.tris[:, 0]])
    rn = np.zeros_like(p)
    for k in range(3):
        np.add.at(rn, s.tris[:, k], fn)
    rn /= np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-12)
    out = []
    for g in range(5):
        m = fl["region"] == g
        if not m.any():
            out.append(0.0)
            continue
        sh = fl["share"]
        base = m & (sh < 0.25 * sh[m].max())
        c = p[base].mean(0)
        n = (sh[m, None] * rn[m]).sum(0)
        n /= np.linalg.norm(n)
        out.append(float(((p[m] - c) @ n).max()))
    return out, s, fl, w, ix


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "C:/OCM/capture/seq")
    hs, *_ = sizes(root)
    for nm, h, r in zip(NAMES, hs, REF):
        print(f"{nm:9} stands out {h:5.2f} units ({h * 1.428:4.1f} cm)   scale {np.clip(h / r, 0.4, 2.5):.2f}")
