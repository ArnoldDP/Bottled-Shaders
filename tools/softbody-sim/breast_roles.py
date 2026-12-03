"""The breast's bone chain by size, offline, on saved captures: the shipped chain (each link a spring on its parent, scaled by the
breast's size) against one with a role per link, from what each bone carries in 3BA's weights:
  Breast01  the base and the chest wall (35% of its skin is flat chest): an attachment, stiff, short reach
  Breast02  the bulk: the breast's mass, its frequency 1/size, its reach x size
  Breast03  the front to the nipple: rides Breast02 with a lag of its own, its reach x size^2 (a flat chest's front anchored, a
            large breast's lagging and rolling)

python breast_roles.py capture_dir [capture_dir ...] [--set name=value ...]

For each capture: the breast's size (region_size.py), the trunk's own up-down travel, the nipple's swing as the game drew it (the
captured swing) and as each chain gives it (calibrated per axis by the shipped chain against the captured swing), and the real
target: the nipple moves relative to the trunk by a share of the trunk's travel that grows with cup size (bare-breast running,
Tasker et al. 2012: vertical 4.2 cm A to 9.9 cm G, against the trunk's ~8-10 cm; a D about 0.65 of it, set as the default body).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bone_springs as B  # noqa: E402
from flesh import BB  # noqa: E402
from region_size import sizes  # noqa: E402

CM = 1.428
# the roles' numbers
R = dict(base_hz=8.0, base_zeta=0.6, base_reach=0.6, mass_hz=3.5, mass_zeta=0.4, mass_reach=3.0, front_mult=2.0, front_zeta=0.4, front_reach=1.0,
         size_pow=1.0)


def chain(pts, dts, links):
    """links: per link (w rad/s, zeta, reach): each a spring driven by its parent's mass (UploadBones), a soft reach"""
    nf = len(dts)
    off = [np.zeros(3) for _ in links]
    vel = [np.zeros(3) for _ in links]
    last, lastV = [None] * len(links), [None] * len(links)
    out = np.zeros((nf, len(links), 3))
    for i in range(nf):
        jdt = min(max(dts[i], 0.0), 0.05)
        up = np.zeros(3)
        for d, (w, z, cap) in enumerate(links):
            bp = pts[d][i] + up
            if last[d] is None or jdt <= 0:
                last[d], lastV[d] = bp, np.zeros(3)
            else:
                bv = (bp - last[d]) / jdt
                vel[d] = vel[d] - (bv - lastV[d])
                h = jdt / 4
                for _ in range(4):
                    vel[d] = vel[d] + (-off[d] * w * w - vel[d] * 2 * z * w) * h
                    off[d] = off[d] + vel[d] * h
                l, k = np.linalg.norm(off[d]), 0.5 * cap
                if l > k and l > 1e-6:
                    o = off[d] / l
                    off[d] = o * (k + k * np.tanh((l - k) / k))
                    ta = min((l - k) / k, 1)
                    vel[d] = vel[d] - o * (vel[d] @ o) * ta * ta
                last[d], lastV[d] = bp, bv
            up = up + off[d]
            out[i, d] = up
    return out


def shipped(size):
    # SoftBody.cpp now: soft 1, w = 2 pi 3.5 (1 + d) / size, zeta 0.4, reach size 6/(1 + d)
    return [(2 * np.pi * 3.5 * (1 + d) / size, 0.4, size * 6.0 / (1 + d)) for d in range(3)]


def roles(size, r):
    s = size ** r["size_pow"]
    wm = 2 * np.pi * r["mass_hz"] / s
    return [(2 * np.pi * r["base_hz"], r["base_zeta"], r["base_reach"]), (wm, r["mass_zeta"], r["mass_reach"] * s),
            (wm * r["front_mult"], r["front_zeta"], r["front_reach"] * s * s)]


def target(size, trunk):
    """the nipple's share of the trunk's travel by size: 0.65 at the default body, rising with cup size (Tasker: A 4.2, G 9.9 cm;
    the large preset stands out about twice the default, read as a G: 9.9/7 = 1.4 x)"""
    share = 0.65 * np.interp(size, [0.4, 1.0, 2.0], [0.6, 1.0, 1.4])
    return share * trunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    r = dict(R)
    for kv in a.set:
        k, v = kv.split("=")
        r[k] = float(v)
    for d in a.dirs:
        root = Path(d)
        hs, s, fl, w, ix = sizes(root)
        size = float(np.clip(hs[0] / 4.15, 0.4, 2.5))
        dts = np.array([f.dt for f in s.frames])
        pts = B.drivers(s, w, ix, "L")
        Rb = B.body_frame(s, w, ix, "L")
        loc = lambda X: np.array([np.linalg.solve(Rb[i], X[i]) for i in range(len(X))]) * CM
        tip = (w * (ix == BB.index("L Breast03"))).sum(1) > 0.6
        trunk = B.rng(loc(pts[0] - pts[0].mean(0)))[2]
        if s.frames[0].swing is None:
            print(f"{root.name}: no swing in this capture")
            continue
        game = B.rng(loc(np.array([f.skin[tip, :, :3].mean(0) @ f.swing[tip].mean(0) for f in s.frames])))
        sh = B.rng(loc(chain(pts, dts, shipped(size))[:, 2]))
        cal = game / np.maximum(sh, 1e-6)
        ro = B.rng(loc(chain(pts, dts, roles(size, r))[:, 2])) * cal
        tg = target(size, trunk)
        print(f"{root.name:6} size {size:.2f}  trunk up {trunk:5.1f} cm   target up {tg:5.1f}   game (shipped) side {game[0]:4.1f} front {game[1]:4.1f} up {game[2]:5.1f}"
              f"   roles side {ro[0]:4.1f} front {ro[1]:4.1f} up {ro[2]:5.1f}")


if __name__ == "__main__":
    main()
