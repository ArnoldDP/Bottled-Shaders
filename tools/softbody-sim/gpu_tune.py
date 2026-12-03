"""Sweep gpu_flesh.py's settings on a capture, in parallel: one line of measures per setting.

python gpu_tune.py "match=0.1" "match=0.1 smooth=0.1" ...   (each argument one setting; empty string = the shipped numbers)
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import gpu_flesh as G  # noqa: E402
from capture import load_shape  # noqa: E402
from flesh import weights  # noqa: E402

ROOT = Path("C:/OCM/capture/seq")


def one(spec: str):
    s = load_shape(ROOT / "3BA")
    w, ix = weights(ROOT / "3BA", s.count)
    p = dict(G.P)
    for kv in spec.split():
        k, v = kv.split("=")
        p[k] = type(G.P[k])(float(v))
    fl = G.build(s, w, ix, p)
    ys = G.run(s, fl, p)
    m = G.measures(s, fl, ys, w, ix)
    r = m["range"]
    return f"{spec or '(shipped)':40} side {r[0]:5.1f} front {r[1]:5.1f} up {r[2]:5.1f}   wobble {m['wobble']:.2f}   tip {m['tip']:.2f} cm  flips {m['flips']}  touching {m['pen']}"


if __name__ == "__main__":
    specs = sys.argv[1:] or [""]
    with Pool(min(len(specs), 8)) as pool:
        for line in pool.imap(one, specs):
            print(line, flush=True)
