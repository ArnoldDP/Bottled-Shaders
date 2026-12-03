"""How the shaft and the opening meet in a capture: per frame, the shaft's radius where it enters, how deep it goes past the
entrance, and how much of the vagina mesh (as the game drew it) sits inside the shaft.

python pen_measure.py capture_dir [--every N]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from capture import load  # noqa: E402


def world(f, p):
    return np.einsum("nij,nj->ni", f.skin, np.concatenate([p, np.ones((len(p), 1))], 1))


def cap_dist(x, c):
    ab = c.b - c.a
    t = np.clip(((x - c.a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    r = abs(c.ra) + (abs(c.rb) - abs(c.ra)) * t
    return np.linalg.norm(x - (c.a + t[:, None] * ab), axis=1) - r, t, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--every", type=int, default=10)
    a = ap.parse_args()
    sh = load(Path(a.dir))
    v = sh["3BA_Vagina"]
    rest_c = v.rest_local.mean(0)
    for i in range(0, len(v.frames), a.every):
        f = v.frames[i]
        x = world(f, f.drawn_local)
        caps = [c for ch in f.shafts for c in ch]
        if not caps:
            print(f"f{i:04d} no shaft")
            continue
        d = np.min([cap_dist(x, c)[0] for c in caps], axis=0)
        # the entrance: rim of the opening = the drawn vertices nearest the shaft's surface
        near = d < 0.5
        tip = caps[-1].b if np.linalg.norm(caps[-1].b - x.mean(0)) < np.linalg.norm(caps[0].a - x.mean(0)) else caps[0].a
        axis = caps[-1].b - caps[0].a
        axis /= np.linalg.norm(axis)
        ent = x[near].mean(0) if near.any() else x.mean(0)
        depth = (tip - ent) @ (axis if (tip - caps[0].a) @ axis > 0 else -axis)
        rads = [abs(c.ra) for c in caps] + [abs(caps[-1].rb)]
        print(f"f{i:04d} caps {len(caps)} radius {min(rads):.2f}-{max(rads):.2f}  depth past entrance {depth:5.2f}  "
              f"touching {int(near.sum()):4d}  inside {int((d < -0.05).sum()):4d}  deepest inside {max(0, -d.min()):.2f}")


if __name__ == "__main__":
    main()
