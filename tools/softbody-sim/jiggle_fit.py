"""Which spring (frequency, damping) gives the nipple a realistic range on a capture's motion.

python jiggle_fit.py [capture root]

One damped spring per axis, driven by the skinned nipple's own acceleration (in the body frame), like the GPU's per-vertex spring.
Calibrated against what the game drew with the current numbers, then swept.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from capture import load_shape  # noqa: E402
from flesh import BB, weights  # noqa: E402

CM = 1.428


def drive(root: Path):
    s = load_shape(root / "3BA")
    w, ix = weights(root / "3BA", s.count)
    wr = (w * np.isin(ix, [BB.index("L Breast03")])).sum(1)
    sel = wr > 0.5 * wr.max()
    P, R, D = [], [], []
    for f in s.frames:
        P.append(f.world(s.rest_local)[sel].mean(0))
        R.append(f.skin[sel, :, :3].mean(0))
        D.append(f.world(f.drawn_local)[sel].mean(0))
    P, R, D = np.array(P), np.array(R), np.array(D)
    dt = np.array([f.dt for f in s.frames])
    game = np.array([np.linalg.solve(R[i], D[i] - P[i]) for i in range(len(P))]) * CM
    return P, R, dt, game


def sim(P, R, dt, hz, z):
    w = 2 * np.pi * hz
    x, v = np.zeros(3), np.zeros(3)
    out = []
    for i in range(len(P)):
        h = max(dt[i], 1e-3)
        if 0 < i < len(P) - 1:
            acc = (P[i + 1] - P[i]) / dt[i + 1] - (P[i] - P[i - 1]) / h
            acc /= 0.5 * (h + dt[i + 1])
        else:
            acc = np.zeros(3)
        a_loc = np.linalg.solve(R[i], -acc)  # the body's acceleration felt backwards by the mass, in the body frame
        for _ in range(4):
            hh = h / 4
            v += (a_loc - w * w * x - 2 * z * w * v) * hh
            x += v * hh
        out.append(x.copy())
    return np.array(out) * CM


def rng(o):
    o = o[len(o) // 5 :]  # past the start-up
    return o.max(0) - o.min(0)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "C:/OCM/capture/seq")
    P, R, dt, game = drive(root)
    g = rng(game)
    base = rng(sim(P, R, dt, 2.0, 0.15))
    cal = g / np.maximum(base, 1e-6)
    print("game (side front up) cm:", np.round(g, 1), "  model at 2.0 Hz z0.15:", np.round(base, 1), "  calibration:", np.round(cal, 2))
    print(" Hz    zeta   side front   up (calibrated)")
    for hz in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
        for z in (0.15, 0.25, 0.35):
            r = rng(sim(P, R, dt, hz, z)) * cal
            print(f"{hz:4.1f}  {z:5.2f}  {r[0]:5.1f} {r[1]:5.1f} {r[2]:5.1f}")


if __name__ == "__main__":
    main()
