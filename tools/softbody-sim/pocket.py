"""Why a capture's cage found (or didn't find) the vagina's pocket: Cage.cpp's test, offline.

A connected piece of a genital shape is the pocket (the canal the cage is carved along) when at least half of its vertices
lie more than a unit from the body's skin (either side). This prints, per piece,
how many vertices are behind and how deep, so a body whose cage came out without a canal shows which way it missed.

  python tools/softbody-sim/pocket.py [--seq C:/OCM/capture/seq]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from capture import load_shape  # noqa: E402


def vertex_normals(p, t):
    n = np.zeros_like(p)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    # outward: away from the body's middle (as Cage.cpp turns them)
    if ((p - p.mean(axis=0)) * n).sum() < 0:
        n = -n
    return n


def pieces(count, t):
    up = np.arange(count)

    def root(a):
        while up[a] != a:
            up[a] = up[up[a]]
            a = up[a]
        return a

    for a, b, c in t:
        up[root(a)] = root(b)
        up[root(b)] = root(c)
    return np.array([root(i) for i in range(count)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="C:/OCM/capture/seq")
    ap.add_argument("--body", default="3BA")
    a = ap.parse_args()
    seq = Path(a.seq)
    body = load_shape(seq / a.body)
    bp, bn = body.rest_local, vertex_normals(body.rest_local, body.tris)
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(bp)
        near = lambda q: tree.query(q, distance_upper_bound=8.0)  # noqa: E731
    except ImportError:
        def near(q):
            d = np.linalg.norm(bp[None] - q[:, None], axis=2)
            i = d.argmin(axis=1)
            return d[np.arange(len(q)), i], i
    for folder in sorted(seq.iterdir()):
        if folder.name == a.body or not (folder / "static.bin").exists():
            continue
        sh = load_shape(folder)
        q = sh.rest_local
        d, i = near(q)
        ok = np.isfinite(d) & (i < len(bp))
        i = np.where(ok, i, 0)
        behind = ~ok | (d > 1.0)  # Cage.cpp's rule: over a unit from the skin (or past 8), whichever side
        depth = np.where(ok, d, np.nan)
        pc = pieces(sh.count, sh.tris)
        print(f"{sh.name}: {sh.count} vertices, {len(np.unique(pc))} pieces")
        for r in np.unique(pc):
            m = pc == r
            n, nb = int(m.sum()), int((behind & m).sum())
            verdict = "POCKET" if 2 * nb >= n else "skin"
            print(f"  piece of {n:5} vertices: {nb:5} over a unit from the skin ({100 * nb / n:5.1f}%), distance to skin median {np.nanmedian(depth[m]):.2f} max {np.nanmax(depth[m]):.2f} -> {verdict}")


if __name__ == "__main__":
    main()
