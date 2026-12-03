"""The opening by bones, offline: each frame, the vagina's own bones (Pussy02 L/R, VaginaB1, Clitoral1) turned and moved so its
entrance fits round the shaft, the mesh skinned by its own bones (not riding the body's cage, which tore it: 2159 triangles over
2x on a missionary capture, against 31 by its own bones).

The fit: small bone moves are linear in the skin (a vertex moves by sum_k w_k (t_k + r_k x (p - o_k))), so each frame is a few
Gauss-Newton steps of least squares: skin the shaft would be inside pushed out to its surface, the rest kept where it is, each
bone's move kept small. In the shape's skin space (all its bones there at bind: the animation never moves them).

python teardrop.py capture_dir [--every N] [--set name=value ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sim  # noqa: E402
from capture import load, load_bones  # noqa: E402
from flesh import weights  # noqa: E402

DRIVEN = ("NPC L Pussy02", "NPC R Pussy02", "VaginaB1", "Clitoral1")
P = dict(blend_hops=6, grip=0.35, grip_reach=0.15, grip_max=0.1, weld=1.0, self_k=1.0, self_thick=0.12, self_ring=0.25, iters=32, memory=0.05, spring=0.6, turns=0, gap=0.05, keep=0.05, reg=0.5, steps=4, rad=1.0, reach=1.5)


def M(t):
    m = np.eye(4)
    m[:3, :3] = t[:9].reshape(3, 3) * t[12]
    m[:3, 3] = t[9:12]
    return m


def rod(r):
    a = np.linalg.norm(r)
    if a < 1e-9:
        return np.eye(3)
    k = r / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class Rig:
    def __init__(self, root: Path, name="3BA_Vagina"):
        self.shape = load(root)[name] if (root / name).exists() else None
        self.names, s2b, self.frames = load_bones(root / name)
        self.w, self.ix = weights(root / name, self.shape.count)
        self.origin = np.array([np.linalg.inv(M(t))[:3, 3] for t in s2b])
        self.s2b = np.array([M(t) for t in s2b])
        self.pelvis = self.names.index("NPC Pelvis [Pelv]")
        self.driven = [self.names.index(n) for n in DRIVEN if n in self.names]
        self.W = np.stack([(self.w * (self.ix == k)).sum(1) for k in self.driven], 1)  # (n, driven)

    def to_world(self, fi):
        """skin space -> world this frame (the pelvis' skinning)"""
        return M(self.frames[fi, self.pelvis, 0]) @ self.s2b[self.pelvis]

    def skin(self, params):
        """skin-space positions with the driven bones moved: params (driven, 6) = turn (axis-angle) about the bone's origin, move"""
        p = self.shape.rest_local
        out = p.copy()
        for j, k in enumerate(self.driven):
            R = rod(params[j, :3])
            q = (p - self.origin[k]) @ R.T + self.origin[k] + params[j, 3:]
            out += self.W[:, j : j + 1] * (q - p)
        return out


def shaft_skin(f, K):
    Ki = np.linalg.inv(K)
    out = []
    for ch in f.shafts:
        for c in ch:
            a = Ki[:3, :3] @ c.a + Ki[:3, 3]
            b = Ki[:3, :3] @ c.b + Ki[:3, 3]
            s = np.cbrt(abs(np.linalg.det(Ki[:3, :3])))
            out.append((a, b, abs(c.ra) * s, abs(c.rb) * s))
    return out


def push_target(x, caps, gap, scale):
    """per point: where the shaft would put it (out to its surface) and whether it is inside"""
    best = np.full(len(x), 1e9)
    tgt = x.copy()
    for a, b, ra, rb in caps:
        ab = b - a
        t = np.clip(((x - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        q = a + t[:, None] * ab
        r = (ra + (rb - ra) * t) * scale + gap
        dv = x - q
        dl = np.maximum(np.linalg.norm(dv, axis=1), 1e-9)
        d = dl - r
        m = d < best
        best = np.where(m, d, best)
        tgt[m] = (q + dv / dl[:, None] * r[:, None])[m]
    return tgt, best < 0, best


FREE = {"NPC L Pussy02": (1, 3, 4, 5), "NPC R Pussy02": (1, 3, 4, 5), "VaginaB1": (4, 5), "Clitoral1": (4, 5)}


def fit(rig, caps, p, init=None):
    nd = len(rig.driven)
    prm = np.zeros((nd, 6)) if init is None else init.copy()
    ext = rig.shape.tube[:, 0, 3] < 0 if getattr(rig.shape, "tube", None) is not None else np.ones(rig.shape.count, bool)
    infl = rig.W.sum(1) > 0.02
    for _ in range(int(p["steps"])):
        x = rig.skin(prm)
        tgt, ins, d = push_target(x, caps, p["gap"], p["rad"])
        # the exterior the shaft reaches (inside, or within reach of its surface) pulled out to it; the rest held
        near = ext & infl & (d < p["reach"])
        wt = np.where(ins & near, 1.0, np.where(near, p["keep"], 0.0))
        sel = wt > 0
        if not sel.any():
            break
        # Jacobian of each selected vertex's move in each bone's 6 params (linearised about the current pose)
        rows, rhs = [], []
        for ax in range(3):
            J = np.zeros((sel.sum(), nd * 6))
            for j, k in enumerate(rig.driven):
                arm = x[sel] - rig.origin[k] - prm[j, 3:]
                wk = rig.W[sel, j]
                e = np.zeros(3)
                e[ax] = 1
                # d(x_ax)/d(turn_c) = (e_c x arm)_ax ; d(x_ax)/d(move_c) = delta
                for c in range(3):
                    ec = np.zeros(3)
                    ec[c] = 1
                    J[:, j * 6 + c] = wk * np.cross(ec, arm)[:, ax]
                J[:, j * 6 + 3 + ax] = wk
            rows.append(J * np.sqrt(wt[sel])[:, None])
            rhs.append((tgt[sel, ax] - x[sel, ax]) * np.sqrt(wt[sel]))
        A = np.concatenate(rows)
        mask = np.zeros(nd * 6, bool)
        for j, k in enumerate(rig.driven):
            for c in FREE.get(rig.names[k], ()):
                mask[j * 6 + c] = True
        if not p.get("turns", 1):
            mask[[j * 6 + c for j in range(nd) for c in range(3)]] = False
        A = A * mask
        b = np.concatenate(rhs)
        lam = p["reg"]
        dp = np.linalg.solve(A.T @ A + lam * np.eye(nd * 6), A.T @ b - lam * prm.ravel())
        prm = prm + dp.reshape(nd, 6)
    return prm


def relax(rig, x_bone, caps, weld_to, p, x_prev=None):
    """the skin layer on the bones' shape: edges toward their bound shape, out of the shaft, the seam pinned; warm from last
    frame. In skin space (bound edges need no turning there)"""
    from flesh import edges_of
    sh = rig.shape
    if not hasattr(rig, "E"):
        rig.E, _ = edges_of(sh.tris)
        rig.deg = np.bincount(rig.E.ravel(), minlength=sh.count).astype(float)
    E = rig.E
    bindv = sh.rest_local[E[:, 1]] - sh.rest_local[E[:, 0]]
    x = x_bone.copy() if x_prev is None else x_prev + 0.0
    on = sh.weld >= 0
    for _ in range(int(p["iters"])):
        x += p["memory"] * (x_bone - x)
        dv = x[E[:, 1]] - x[E[:, 0]]
        corr = (dv - bindv) * (0.5 * p["spring"])
        acc = np.zeros_like(x)
        np.add.at(acc, E[:, 0], corr)
        np.add.at(acc, E[:, 1], -corr)
        x += acc / np.maximum(rig.deg, 1)[:, None] * 2
        tgt, ins, d = push_target(x, caps, p["gap"], p["rad"])
        x[ins] = tgt[ins]
        if p["self_k"] > 0:
            x = self_push(sh.rest_local, x, p, on)
        if weld_to is not None and p["weld"] > 0:
            x[on] += p["weld"] * (weld_to - x[on])
    return x


def self_push(rest, x, p, held):
    """cloth-style self-collision (gpu_flesh.self_push, the vagina's own sizes): skin far apart along the surface (past the
    one-ring) kept at least self_thick apart, or as near as it was at rest when nearer (the closed labia touch by design)"""
    from scipy.spatial import cKDTree
    pr = cKDTree(x).query_pairs(p["self_thick"], output_type="ndarray")
    if not len(pr):
        return x
    rd = np.linalg.norm(rest[pr[:, 0]] - rest[pr[:, 1]], axis=1)
    far = rd > p["self_ring"]
    pr, rd = pr[far], rd[far]
    if not len(pr):
        return x
    d = x[pr[:, 1]] - x[pr[:, 0]]
    L = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    c = np.maximum(np.minimum(p["self_thick"], rd) - L, 0) * 0.5 * p["self_k"]
    mv = (c / L)[:, None] * d
    dx = np.zeros_like(x)
    cnt = np.zeros(len(x))
    np.add.at(dx, pr[:, 0], -mv)
    np.add.at(dx, pr[:, 1], mv)
    np.add.at(cnt, pr.ravel(), 1)
    dx /= np.maximum(cnt, 1)[:, None]
    dx[held] = 0
    return x + dx


def own_share(sh, hops):
    """per vertex: how much the vagina's own bones skin it, 0 at the seam to 1 hops rings in, smooth"""
    from flesh import edges_of
    E, _ = edges_of(sh.tris)
    d = np.full(sh.count, np.inf)
    d[sh.weld >= 0] = 0
    for _ in range(int(hops) + 2):
        nd = d.copy()
        np.minimum.at(nd, E[:, 0], d[E[:, 1]] + 1)
        np.minimum.at(nd, E[:, 1], d[E[:, 0]] + 1)
        d = nd
    t = np.clip(d / hops, 0, 1)
    return t * t * (3 - 2 * t)


def grip_slide(x, c0, c1, p):
    """grip: skin touching the shaft carried by part of its slide along itself since last frame (the entrance and the labia
    minora drawn in and out with each stroke), at most grip_max a frame; the springs and the pull to the bones' shape take it
    back, so it lags and returns"""
    best = np.full(len(x), 1e9)
    mv = np.zeros_like(x)
    for (a0, b0, _, _), (a1, b1, ra, rb) in zip(c0, c1):
        ab = b1 - a1
        L2 = max(ab @ ab, 1e-9)
        t = np.clip(((x - a1) @ ab) / L2, 0, 1)
        q1 = a1 + t[:, None] * ab
        q0 = a0 + t[:, None] * (b0 - a0)
        d = np.linalg.norm(x - q1, axis=1) - (ra + (rb - ra) * t)
        m = d < best
        best = np.where(m, d, best)
        ax = ab / np.sqrt(L2)
        mv[m] = (ax[None, :] * ((q1 - q0) @ ax)[:, None])[m]
    touch = np.clip(1 - best / p["grip_reach"], 0, 1)[:, None]
    out = mv * touch * p["grip"]
    l = np.linalg.norm(out, axis=1, keepdims=True)
    return out * np.minimum(1, p["grip_max"] / np.maximum(l, 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    p = dict(P)
    for kv in a.set:
        k, v = kv.split("=")
        p[k] = float(v)
    rig = Rig(Path(a.dir))
    shapes = load(Path(a.dir))
    xr = None
    prev_caps = None
    sh = rig.shape
    T = sh.tris
    sc = None
    prm = None
    for fi in range(len(sh.frames)):
        f = sh.frames[fi]
        K = rig.to_world(fi)
        caps = shaft_skin(f, K)
        prm = fit(rig, caps, p, prm)
        x = rig.skin(prm)
        # near the seam, the skinning the body has there (the captured rows: riding the body's cage), fading to the vagina's own
        # bones over blend_hops rings: the seam lands where the body is, the opening is the bones'
        if p["blend_hops"] > 0:
            if not hasattr(rig, "own"):
                rig.own = own_share(sh, p["blend_hops"])
            Ki = np.linalg.inv(K)
            ride = f.world(sh.rest_local) @ Ki[:3, :3].T + Ki[:3, 3]
            x = ride + rig.own[:, None] * (x - ride)
        body = shapes.get("3BA")
        weld_to = None
        if body is not None and (sh.weld >= 0).any():
            bf = body.frames[fi]
            bw = bf.world(bf.drawn_local)[sh.weld[sh.weld >= 0]]
            Ki = np.linalg.inv(K)
            weld_to = bw @ Ki[:3, :3].T + Ki[:3, 3]
        warm = None
        if fi and xr is not None:
            warm = xr
            if p["grip"] > 0 and prev_caps is not None and len(prev_caps) == len(caps):
                warm = xr + grip_slide(xr, prev_caps, caps, p)
        xr = relax(rig, x, caps, weld_to, p, warm)
        prev_caps = caps
        if fi % a.every:
            continue
        x0 = rig.skin(np.zeros_like(prm))
        game_skin = (np.linalg.inv(K) @ np.c_[f.world(f.drawn_local), np.ones(sh.count)].T).T[:, :3]
        out = []
        for tag, X in (("game", game_skin), ("bones", x), ("bones+skin", xr)):
            _, ins, d = push_target(X, caps, 0.0, 1.0)
            ext = sh.tube[:, 0, 3] < 0
            d = np.where(ext, d, 1.0)
            er = sim.edge_ratio(X, sh.rest_local, T)
            nb, nn = sim.normals(sh.rest_local, T), sim.normals(X, T)
            out.append(f"{tag}: inside {int((d < -0.05).sum()):4d} x2+ {int((er > 2).sum()):4d} flipped {int((np.einsum('ni,ni->n', nb, nn) < 0).sum()):4d}")
        if weld_to is not None:
            out.append(f"seam gap {np.linalg.norm(xr[sh.weld >= 0] - weld_to, axis=1).max():.2f}")
        tch = (sh.tube[:, 0, 3] < 0) & (push_target(xr, caps, 0.0, 1.0)[2] < 0.15)
        if tch.any() and caps:
            a_, b_ = caps[0][0], caps[-1][1]
            axd = (b_ - a_) / np.linalg.norm(b_ - a_)
            out.append(f"drag {float(((xr[tch] - x[tch]) @ axd).mean()):+.2f}")
        moves = " ".join(f"{DRIVEN[j].split()[-1]}: turn {np.degrees(np.linalg.norm(prm[j, :3])):4.0f}deg move {np.linalg.norm(prm[j, 3:]):4.2f}"
                         for j in range(len(rig.driven)))
        print(f"f{fi:04d} | " + " | ".join(out) + f"\n        {moves}")
        if p.get("export", -1) == fi:
            od = Path("C:/OCM/capture/td_export") / a.tag
            od.mkdir(parents=True, exist_ok=True)
            for tag, X in (("game", game_skin), ("bones", x), ("skin", xr), ("closed", x0)):
                sim.write_obj(od / f"{tag}.obj", X, T, np.ones(sh.count, bool))
            vs, fs = [], []
            for a_, b_, ra, rb in caps:
                ax = b_ - a_
                z = ax / np.linalg.norm(ax)
                xx = np.cross(z, [0, 0, 1] if abs(z[2]) < 0.9 else [1, 0, 0])
                xx /= np.linalg.norm(xx)
                yy = np.cross(z, xx)
                base = len(vs)
                for e, r in ((a_, ra), (b_, rb)):
                    for k in range(24):
                        t = 2 * np.pi * k / 24
                        vs.append(e + r * (np.cos(t) * xx + np.sin(t) * yy))
                for k in range(24):
                    a0, a1 = base + k, base + (k + 1) % 24
                    fs += [(a0, a1, a1 + 24), (a0, a1 + 24, a0 + 24)]
            with (od / "shaft.obj").open("w") as fo:
                for v in vs:
                    fo.write(f"v {v[0]} {v[1]} {v[2]}\n")
                for t3 in fs:
                    fo.write(f"f {t3[0] + 1} {t3[1] + 1} {t3[2] + 1}\n")
            print("exported", od)


if __name__ == "__main__":
    main()
