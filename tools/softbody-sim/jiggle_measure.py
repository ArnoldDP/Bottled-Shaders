"""How much the flesh moves against the skinned pose in a capture, in the body's own frame, against bare-breast running data.

python jiggle_measure.py [capture root] [--shape 3BA]

Per region (each nipple, each buttock, the belly): the drawn-minus-skinned offset of its centre, turned into the region's bone
frame, then its range (peak to peak, cm) per axis, its dominant frequency and how fast it settles. Reference, unsupported
breast, running (Scurr et al. 2010; Tasker et al. 2012, A-G cups): vertical 4.2-9.9 cm, side 1.8-6.2 cm, front-back 3.0-5.9 cm;
walking about a quarter of that (resultant 4.2 cm against 15.2 cm running).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from capture import load_shape  # noqa: E402
from flesh import BB, weights  # noqa: E402

CM = 1.428  # cm per game unit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="C:/OCM/capture/seq")
    ap.add_argument("--shape", default="3BA")
    a = ap.parse_args()
    s = load_shape(Path(a.root) / a.shape)
    w, ix = weights(Path(a.root) / a.shape, s.count)
    regions = {"L nipple": ["L Breast03"], "R nipple": ["R Breast03"], "L butt": ["NPC L Butt"], "R butt": ["NPC R Butt"], "belly": ["NPC Belly"]}
    dts = np.array([f.dt for f in s.frames])
    print(f"{len(s.frames)} frames, {dts.sum():.2f} s, dt {dts.mean() * 1000:.1f} ms")
    for name, bones in regions.items():
        bi = [BB.index(b) for b in bones if b in BB]
        wr = (w * np.isin(ix, bi)).sum(1)
        sel = wr > 0.5 * wr.max() if wr.max() > 0 else None
        if sel is None or not sel.any():
            continue
        off = []
        for f in s.frames:
            d = f.world(f.drawn_local)[sel] - f.world(s.rest_local)[sel]  # drawn against skinned
            R = f.skin[sel, :, :3]
            loc = np.linalg.solve(R, d[..., None])[..., 0]  # in the shape's own (body) frame: x side, y front, z up
            off.append(loc.mean(0))
        off = np.array(off) * CM
        rng = off.max(0) - off.min(0)
        z = off[:, 2] - off[:, 2].mean()
        sp = np.abs(np.fft.rfft(z * np.hanning(len(z))))
        fq = np.fft.rfftfreq(len(z), dts.mean())
        k = 1 + np.argmax(sp[1:])
        print(f"{name:9} range cm side {rng[0]:5.1f}  front {rng[1]:5.1f}  up {rng[2]:5.1f}   sag {off[:, 2].mean():5.1f}   main freq {fq[k]:.1f} Hz")
        print("          up over time:", " ".join(f"{v:+.1f}" for v in z[::5]))


if __name__ == "__main__":
    main()
