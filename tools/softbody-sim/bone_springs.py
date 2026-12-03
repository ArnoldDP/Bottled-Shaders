"""The bone springs (SoftBody.cpp UploadBones: each soft bone's flesh a damped spring, 3BA's Breast01-03 a chain) offline, on a capture.

python bone_springs.py [capture root] [--set name=value ...] [--sweep]

Each bone's driver is recovered from the capture: a point riding the bone (the rest centroid of the skin it moves alone, through
that skin's rows). The chain is stepped as the game does (4 substeps a frame, each link driven by its parent's mass), and the
breast's swing (what the skin gets: the tip's total) is compared to the captured swing, then measured against bare-breast data.
Reference, nipple relative to the trunk, unsupported (Scurr et al. 2010; Tasker et al. 2012, A-G cups): running up 4.2-9.9 cm,
side 1.8-6.2, front-back 3.0-5.9; jumping a little more. Peak to peak.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from capture import load_shape  # noqa: E402
from flesh import BB, weights  # noqa: E402

CM = 1.428
# the shipped numbers (soft = 1 for a breast): w = 2 pi (8 - 4.5 soft)(1 + min(d, 2)), zeta = 0.7 - 0.3 soft, a soft reach (1 + 5 soft)/(1 + min(d, 2))
P = dict(hz=3.5, link=1.0, zeta=0.4, cap=6.0, soft_cap=1.0, sub=4)  # shipped now; before: hz 2.6, link 0.4, zeta 0.15, a hard cap


def drivers(s, w, ix, side):
    pts = []
    for k in (1, 2, 3):
        b = BB.index(f"{side} Breast0{k}")
        wb = (w * (ix == b)).sum(1)
        sel = wb > 0.6
        if sel.sum() < 3:
            sel = wb >= np.sort(wb)[-20]
        c = s.rest_local[sel].mean(0)
        pts.append(np.array([f.world(np.repeat(c[None], sel.sum(), 0))[...].mean(0) if False else (f.skin[sel, :, :3].mean(0) @ c + f.skin[sel, :, 3].mean(0)) for f in s.frames]))
    return pts  # world points per frame, Breast01..03


def step_chain(pts, dts, p):
    nf = len(dts)
    off = [np.zeros(3) for _ in range(3)]
    vel = [np.zeros(3) for _ in range(3)]
    last, lastV, tot = [None] * 3, [None] * 3, [np.zeros(3)] * 3
    out = np.zeros((nf, 3, 3))
    for i in range(nf):
        jdt = min(max(dts[i], 0.0), 0.05)
        up = np.zeros(3)
        for d in range(3):
            bp = pts[d][i] + up
            if last[d] is None or jdt <= 0:
                last[d], lastV[d], off[d], vel[d] = bp, np.zeros(3), np.zeros(3), np.zeros(3)
                tot[d] = up
            else:
                bv = (bp - last[d]) / jdt
                w = 2 * np.pi * p["hz"] * (1 + p["link"] * min(d, 2))
                z = p["zeta"]
                vel[d] = vel[d] - (bv - lastV[d])
                h = jdt / p["sub"]
                for _ in range(int(p["sub"])):
                    vel[d] = vel[d] + (-off[d] * w * w - vel[d] * 2 * z * w) * h
                    off[d] = off[d] + vel[d] * h
                cap = p["cap"] / (1 + min(d, 2))
                l = np.linalg.norm(off[d])
                if p["soft_cap"] > 0:  # a soft reach instead of a wall: past half of it eased in, the speed along it too
                    k = 0.5 * cap
                    if l > k:
                        o = off[d] / l
                        off[d] = o * (k + k * np.tanh((l - k) / k))
                        ta = min((l - k) / k, 1)
                        vel[d] = vel[d] - o * (vel[d] @ o) * ta * ta
                elif l > cap:
                    off[d] *= cap / l
                    vel[d] *= 0.5
                last[d], lastV[d] = bp, bv
                tot[d] = up + off[d]
            up = tot[d]
            out[i, d] = tot[d]
    return out


def body_frame(s, w, ix, side):
    """the trunk's axes per frame (the chest's skin rows: Spine2), to measure against"""
    b = BB.index("NPC Spine2 [Spn2]")
    sel = (w * (ix == b)).sum(1) > 0.9
    return np.array([f.skin[sel, :, :3].mean(0) for f in s.frames])


def rng(o):
    o = o[len(o) // 5 :]
    return o.max(0) - o.min(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="C:/OCM/capture/seq")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    s = load_shape(root / "3BA")
    w, ix = weights(root / "3BA", s.count)
    dts = np.array([f.dt for f in s.frames])
    pts = drivers(s, w, ix, "L")
    Rb = body_frame(s, w, ix, "L")
    loc = lambda X: np.array([np.linalg.solve(Rb[i], X[i]) for i in range(len(X))]) * CM  # world offsets into the trunk's axes, cm

    # the captured swing at the nipple (the skin's share of the bones' springs, in the shape's space): into the trunk's axes
    tip = (w * (ix == BB.index("L Breast03"))).sum(1) > 0.6
    if s.frames[0].swing is not None:
        cap_sw = np.array([f.skin[tip, :, :3].mean(0) @ f.swing[tip].mean(0) for f in s.frames])
        print("captured swing (side front up) cm:", np.round(rng(loc(cap_sw)), 1))
    p = dict(P)
    for kv in a.set:
        k, v = kv.split("=")
        p[k] = float(v)
    sim = step_chain(pts, dts, p)[:, 2]
    print("offline chain (shipped numbers)   :" if not a.set else f"offline chain {' '.join(a.set)}:", np.round(rng(loc(sim)), 1))
    drv = pts[0] - pts[0][0]
    print(f"{len(dts)} frames, {dts.sum():.2f} s; the chain's root moved (world, cm) {np.round(rng(drv) * CM, 1)}")
    if a.sweep:
        print(" root Hz  zeta  cap  soft   side front   up")
        for hz in (2.6, 3.0, 3.5, 4.0):
            for z in (0.15, 0.25, 0.35, 0.5):
                for cap, sc in ((6.0, 0), (6.0, 1), (4.0, 1)):
                    q = dict(P, hz=hz, zeta=z, cap=cap, soft_cap=sc)
                    r = rng(loc(step_chain(pts, dts, q)[:, 2]))
                    print(f" {hz:5.1f}  {z:4.2f}  {cap:3.0f}  {sc:3.0f}   {r[0]:5.1f} {r[1]:5.1f} {r[2]:5.1f}")


if __name__ == "__main__":
    main()
