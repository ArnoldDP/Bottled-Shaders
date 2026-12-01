"""Offline harness for the soft body's vagina opening (3BA / BHUNP, whose vagina is its own shape).

Capture in game: create an empty file C:/OCM/capture/capture.txt during a scene; the next 150 frames of every
deformed shape land in C:/OCM/capture/seq/. Then:

  python tools/softbody-sim/sim.py report                       # per frame: what goes wrong, for each method
  python tools/softbody-sim/sim.py report --methods game teardrop --every 5
  python tools/softbody-sim/sim.py export --frame 60 --method game --out build/softbody-sim
      # OBJs of the region round the canal (body, vagina, shafts) for Blender (blender_view.py)

Metrics, over the triangles the opening reaches (a vertex with opening weight > 0):
  flipped    triangles facing over 90 degrees from rest (a wall turning round the shaft counts too: a rough measure)
  folds      creases: neighbouring triangles nearly flat at rest that now face apart (the skin folded back on itself)
  stretched  triangles with an edge over 3x its rest length
  crossed    vertices that rest clearly on one side of the slit and are now on the other
  weld       the largest gap between the vagina's open edge and the body vertex it is stitched to
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from capture import Frame, Shape, load  # noqa: E402
from methods import METHODS  # noqa: E402

BODY, RIDERS = "3BA", ("3BA_Vagina", "BaseShapeVagina", "BaseShapeCanal")


def normals(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def edge_ratio(p: np.ndarray, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    out = np.zeros(len(t))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        lc = np.linalg.norm(p[t[:, i]] - p[t[:, j]], axis=1)
        lr = np.maximum(np.linalg.norm(r[t[:, i]] - r[t[:, j]], axis=1), 1e-4)
        out = np.maximum(out, lc / lr)
    return out


def adjacent_pairs(t: np.ndarray) -> np.ndarray:
    """pairs of triangles sharing an edge"""
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    e.sort(axis=1)
    f = np.tile(np.arange(len(t)), 3)
    key = e[:, 0] * (t.max() + 1) + e[:, 1]
    o = np.argsort(key, kind="stable")
    k, f = key[o], f[o]
    same = k[1:] == k[:-1]
    return np.stack([f[:-1][same], f[1:][same]], axis=1)


def folds(now: np.ndarray, rest_w: np.ndarray, t: np.ndarray) -> int:
    """creases made: neighbouring triangles that met at under 60 degrees at rest and now face apart by over 120 (the skin
    folded back on itself), whatever way the pair as a whole has turned"""
    pr = adjacent_pairs(t)
    if not len(pr):
        return 0
    nr, nn = normals(rest_w, t), normals(now, t)
    rest_c = np.einsum("ni,ni->n", nr[pr[:, 0]], nr[pr[:, 1]])
    now_c = np.einsum("ni,ni->n", nn[pr[:, 0]], nn[pr[:, 1]])
    return int(((rest_c > 0.5) & (now_c < -0.5)).sum())


def region(shape: Shape) -> np.ndarray:
    if shape.opening is None:
        return np.zeros(shape.count, bool)
    return shape.opening[:, 2, 2] > 0


def metrics(shape: Shape, frame: Frame, rest_w: np.ndarray, now: np.ndarray) -> dict:
    reg = region(shape)
    t = shape.tris[reg[shape.tris].any(axis=1)]
    out = {"tris": len(t)}
    if len(t):
        out["flipped"] = int((np.einsum("ni,ni->n", normals(now, t), normals(rest_w, t)) < 0).sum())
        out["stretched"] = int((edge_ratio(now, rest_w, t) > 3).sum())
        out["folds"] = folds(now, rest_w, t)
    if shape.opening is not None:
        A, B = shape.opening[:, 0], shape.opening[:, 1]
        sa, sb = frame.rot(A[:, :3]), frame.rot(B[:, :3])
        cr = rest_w - sa * A[:, 3:4] - sb * B[:, 3:4]
        side_now = np.einsum("ni,ni->n", now - cr, sb)
        clear = reg & (np.abs(B[:, 3]) > 0.15) & (shape.opening[:, 2, 2] > 0.5)
        out["crossed"] = int((clear & (np.sign(side_now) != np.sign(B[:, 3]))).sum())
    return out


def run(shapes: dict[str, Shape], method: str, fi: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    body = shapes.get(BODY)
    for name, sh in shapes.items():
        if fi >= len(sh.frames):
            continue
        fr = sh.frames[fi]
        rw = fr.world(sh.rest_local)
        out[name] = (rw, METHODS[method](sh, fr, rw, body))
    return out


def cmd_report(shapes, a):
    n = min(len(s.frames) for s in shapes.values())
    print(f"{n} frames; shapes: " + ", ".join(f"{k} ({v.count} vertices)" for k, v in shapes.items()))
    for fi in range(0, n, a.every):
        for m in a.methods:
            res = run(shapes, m, fi)
            parts = []
            for name, (rw, now) in res.items():
                sh = shapes[name]
                if not region(sh).any():
                    continue
                mt = metrics(sh, sh.frames[fi], rw, now)
                parts.append(f"{name}: " + " ".join(f"{k} {v}" for k, v in mt.items() if k != "tris"))
            body = res.get(BODY)
            for r in RIDERS:
                if r in res and body is not None:
                    w = shapes[r].weld
                    on = w >= 0
                    if on.any():
                        gap = np.linalg.norm(res[r][1][on] - body[1][w[on]], axis=1).max()
                        parts.append(f"weld {gap:.3f}")
            shaft = ""
            fr0 = next(iter(shapes.values())).frames[fi]
            if fr0.shafts:
                shaft = f"shafts {len(fr0.shafts)}"
            print(f"f{fi:04} {m:9} {shaft:9} | " + " | ".join(parts))


def write_obj(path: Path, p: np.ndarray, t: np.ndarray, keep: np.ndarray):
    idx = np.full(len(p), -1)
    sel = np.nonzero(keep)[0]
    idx[sel] = np.arange(len(sel))
    tt = t[keep[t].all(axis=1)]
    with path.open("w") as f:
        for v in p[sel]:
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for a, b, c in idx[tt] + 1:
            f.write(f"f {a} {b} {c}\n")


def capsule_obj(path: Path, chains, seg=16):
    vs, fs = [], []
    for chain in chains:
        for c in chain:
            ax = c.b - c.a
            L = np.linalg.norm(ax)
            if L < 1e-6:
                continue
            z = ax / L
            x = np.cross(z, [0, 0, 1] if abs(z[2]) < 0.9 else [1, 0, 0])
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            base = len(vs)
            for end, r in ((c.a, c.ra), (c.b, c.rb)):
                for k in range(seg):
                    th = 2 * np.pi * k / seg
                    vs.append(end + r * (np.cos(th) * x + np.sin(th) * y))
            for k in range(seg):
                a0, a1 = base + k, base + (k + 1) % seg
                fs.append((a0, a1, a1 + seg))
                fs.append((a0, a1 + seg, a0 + seg))
    with path.open("w") as f:
        for v in vs:
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for a, b, c in fs:
            f.write(f"f {a + 1} {b + 1} {c + 1}\n")


def cmd_export(shapes, a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = run(shapes, a.method, a.frame)
    # the region round the canal: the opening's vertices and anything within a.radius of them (rest)
    centre = []
    for name, (rw, _) in res.items():
        reg = region(shapes[name])
        if reg.any():
            centre.append(rw[reg])
    if not centre:
        sys.exit("no opening coordinates in this capture (a body of one shape, or none near the canal)")
    c = np.concatenate(centre)
    lo, hi = c.min(axis=0) - a.radius, c.max(axis=0) + a.radius
    for name, (rw, now) in res.items():
        keep = ((rw >= lo) & (rw <= hi)).all(axis=1)
        write_obj(out / f"{name}_{a.method}_f{a.frame:04}.obj", now, shapes[name].tris, keep)
        if a.method != "rest":
            write_obj(out / f"{name}_rest_f{a.frame:04}.obj", rw, shapes[name].tris, keep)
    capsule_obj(out / f"shafts_f{a.frame:04}.obj", next(iter(shapes.values())).frames[a.frame].shafts)
    mid = c.mean(axis=0)
    (out / "centre.txt").write_text(f"{mid[0]:.4f} {mid[1]:.4f} {mid[2]:.4f}\n")
    print(f"wrote {out} (centre {mid.round(2)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="C:/OCM/capture/seq")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--methods", nargs="+", default=["game", "teardrop"])
    r.add_argument("--every", type=int, default=10)
    e = sub.add_parser("export")
    e.add_argument("--frame", type=int, required=True)
    e.add_argument("--method", default="game")
    e.add_argument("--out", default="build/softbody-sim")
    e.add_argument("--radius", type=float, default=6.0)
    a = ap.parse_args()
    if not Path(a.seq).is_dir():
        sys.exit(f"no capture in {a.seq}: create C:/OCM/capture/capture.txt in game during a scene first")
    shapes = load(Path(a.seq))
    if not shapes:
        sys.exit(f"no capture in {a.seq}")
    {"report": cmd_report, "export": cmd_export}[a.cmd](shapes, a)


if __name__ == "__main__":
    main()
