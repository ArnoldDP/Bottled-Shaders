"""Where the nipple's shape breaks in a capture: its own deformation (not its jiggle) and its triangles.

python nipple_check.py [capture root]

Per frame, for each breast's tip (Breast03-weighted vertices): the drawn shape against the skinned one after the best rigid fit
(what's left is distortion), the most stretched or squashed edge there, the flipped triangles, and how the edge lengths there
compare to the rest of the breast (mesh density).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from capture import load_shape  # noqa: E402
from flesh import BB, edges_of, weights  # noqa: E402

CM = 1.428


def rigid_resid(X, Q):
    cx, cq = X.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((X - cx).T @ (Q - cq))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return np.linalg.norm((Q - cq) @ R.T + cx - X, axis=1)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "C:/OCM/capture/seq")
    s = load_shape(root / "3BA")
    w, ix = weights(root / "3BA", s.count)
    E, _ = edges_of(s.tris)
    L0 = np.linalg.norm(s.rest_local[E[:, 0]] - s.rest_local[E[:, 1]], axis=1)
    for side in ("L", "R"):
        tip = (w * np.isin(ix, [BB.index(f"{side} Breast03")])).sum(1) > 0.3
        brst = (w * np.isin(ix, [BB.index(f"{side} Breast0{k}") for k in (1, 2, 3)])).sum(1) > 0.3
        et = tip[E].all(1)
        tt = tip[s.tris].all(1)
        eb = brst[E].all(1) & ~et
        print(f"{side} tip: {tip.sum()} verts, edge median {np.median(L0[et]) * CM:.2f} cm vs rest of breast {np.median(L0[eb]) * CM:.2f} cm (min {L0[et].min() * CM:.3f})")
        worst = []
        for i, f in enumerate(s.frames):
            g, t = f.world(f.drawn_local), f.world(s.rest_local)
            r = rigid_resid(g[tip], t[tip]).max() * CM
            er = np.linalg.norm(g[E[et, 0]] - g[E[et, 1]], axis=1) / np.linalg.norm(t[E[et, 0]] - t[E[et, 1]], axis=1)
            nt = np.cross(t[s.tris[tt, 1]] - t[s.tris[tt, 0]], t[s.tris[tt, 2]] - t[s.tris[tt, 0]])
            ng = np.cross(g[s.tris[tt, 1]] - g[s.tris[tt, 0]], g[s.tris[tt, 2]] - g[s.tris[tt, 0]])
            cosn = np.einsum("ij,ij->i", nt, ng) / (np.linalg.norm(nt, axis=1) * np.linalg.norm(ng, axis=1) + 1e-12)
            worst.append((r, er.max(), er.min(), int((cosn < 0).sum()), np.degrees(np.arccos(np.clip(cosn, -1, 1))).max()))
        W = np.array(worst)
        print(f"  distortion after rigid fit cm: median {np.median(W[:, 0]):.2f} max {W[:, 0].max():.2f} (frame {W[:, 0].argmax()})")
        print(f"  edge ratio: max {W[:, 1].max():.2f} min {W[:, 2].min():.2f}   flipped tris max {int(W[:, 3].max())}   worst normal turn {W[:, 4].max():.0f} deg")
        print("  distortion over time:", " ".join(f"{v:.1f}" for v in W[::6, 0]))


if __name__ == "__main__":
    main()
