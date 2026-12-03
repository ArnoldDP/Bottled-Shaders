"""The GPU flesh solver (SoftBody.cpp: plainIn, fleshSum, fleshRelax, plainOut; Cage.cpp: BuildFlesh), step for step, on a capture.

python gpu_flesh.py [capture root] [--frames N] [--set name=value ...] [--export DIR]

Works as the GPU does, in the body's own (bind) space: each vertex an offset y from its rest place, its target there (no hands:
zero), the bones' frame from the capture's skin rows. Prints how it compares to what the game drew (same numbers should match),
and the measures to tune by:
  range     the nipple's travel against the skinned pose, cm per axis (bare-breast running: up 4-10, side 2-6, front 3-6)
  wobble    of the breast's motion, the part that is not the breast moving as one rigid piece (its own deformation), mean cm.
            0 is a lump; real flesh ripples: the base held, the tip lagging and swinging further
  tip       nipple: distortion after its own rigid fit (cm, max) and flipped triangles (max per frame)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from capture import load_shape  # noqa: E402
from flesh import BB, soft_of, weights  # noqa: E402

CM = 1.428
# the shader's numbers (ea84d2839: the bone springs carry the swing, the skin a local layer on top)
P = dict(hz=5.0, zeta=0.4, match=0.1, smooth=0.3, squash=3e-4, gravity=0.0, inward=0.15, volume=0.3, pairs=4, sub_hz=120.0, local=0.35,
         tr_breast=2.0, tr_butt=1.6, tr_belly=1.2, tr_other=1.0, dense=1.0, firm=0.3, reach=8.0, border=3.0, nsmooth=0, densefree=1.0,
         self_on=1.0, self_thick=0.4, self_ring=0.6, self_k=2.0)  # the shader's kSelf*
REGIONS = [["L Breast01", "L Breast02", "L Breast03"], ["R Breast01", "R Breast02", "R Breast03"], ["NPC L Butt"], ["NPC R Butt"], ["NPC Belly"]]


def build(s, w, ix, p):
    """Cage.cpp BuildFlesh"""
    n = s.count
    pos = s.rest_local
    q = np.floor(pos * 1000).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    rep = first[inv.ravel()]
    tri = rep[s.tris]
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    E, cnt = np.unique(e, axis=0, return_counts=True)
    held = np.zeros(n, bool)
    held[E[cnt == 1].ravel()] = True
    held = held[rep]
    deg = np.bincount(E.ravel(), minlength=n).astype(float)
    isrep = rep == np.arange(n)

    def smooth(v, rounds):
        for _ in range(rounds):
            acc = np.zeros(n)
            np.add.at(acc, E[:, 0], v[E[:, 1]])
            np.add.at(acc, E[:, 1], v[E[:, 0]])
            o = np.where(isrep & (deg > 0), 0.5 * v + 0.5 * acc / np.maximum(deg, 1), v)
            v = o
        return v[rep]

    Le = np.linalg.norm(pos[E[:, 0]] - pos[E[:, 1]], axis=1)
    G = coo_matrix((np.concatenate([Le, Le]), (np.concatenate([E[:, 0], E[:, 1]]), np.concatenate([E[:, 1], E[:, 0]]))), shape=(n + 1, n + 1)).tolil()

    def along(mark):
        g = G.copy()
        src = np.where(mark & isrep)[0]
        g[n, src] = 1e-9
        d = dijkstra(g.tocsr(), directed=True, indices=n)[:n]
        return d[rep]

    soft = (w * np.array([soft_of(b) for b in BB])[ix]).sum(1)
    soft = smooth(soft, 60)
    f = np.clip(soft / 0.75, 0, 1) * np.clip(along(soft < p["firm"]) / p["reach"], 0, 1) * np.clip(along(held) / p["border"], 0, 1) ** 2
    region = np.full(n, -1)
    share = np.zeros(n)
    for g, names in enumerate(REGIONS):
        wr = (w * np.isin(ix, [BB.index(b) for b in names if b in BB])).sum(1)
        wr = smooth(wr, 20)
        m = np.clip(wr * 1.5, 0, 1) * f
        take = (m > 0.02) & (m > share)
        share[take], region[take] = m[take], g
    # ring normal at rest (ringN): the fan's cross products
    fn = np.cross(pos[s.tris[:, 1]] - pos[s.tris[:, 0]], pos[s.tris[:, 2]] - pos[s.tris[:, 0]])
    rn = np.zeros((n, 3))
    for k in range(3):
        np.add.at(rn, s.tris[:, k], fn)
    rn /= np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-12)
    # the floor's and the volume's direction: the rest normal smoothed over the skin (the nipple's own normals fan out: pushed along
    # them its tiny triangles were shoved apart and folded)
    for _ in range(int(p["nsmooth"])):
        acc = np.zeros((n, 3))
        np.add.at(acc, E[:, 0], rn[E[:, 1]])
        np.add.at(acc, E[:, 1], rn[E[:, 0]])
        rn = np.where((deg > 0)[:, None], 0.5 * rn + 0.5 * acc / np.maximum(deg, 1)[:, None], rn)[rep]
        rn /= np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-12)
    return dict(rep=rep, E=E, held=held, f=f, region=region, share=share, rn=rn, L0=Le)


def self_push(p0, y, fl, p, held):
    from scipy.spatial import cKDTree
    x = p0 + y
    pr = cKDTree(x).query_pairs(p["self_thick"], output_type="ndarray")
    if not len(pr):
        return y
    rd = np.linalg.norm(p0[pr[:, 0]] - p0[pr[:, 1]], axis=1)
    far = rd > p["self_ring"]  # its own neighbours (the one-ring): the edges keep those
    pr, rd = pr[far], rd[far]
    if not len(pr):
        return y
    d = x[pr[:, 1]] - x[pr[:, 0]]
    L = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    # never nearer than the thickness, or than they were at rest if nearer already (a crease, the closed labia: touching by design)
    c = np.maximum(np.minimum(p["self_thick"], rd) - L, 0) * 0.5 * p["self_k"]
    mv = (c / L)[:, None] * d
    dx = np.zeros_like(y)
    cnt = np.zeros(len(y))
    np.add.at(dx, pr[:, 0], -mv)
    np.add.at(dx, pr[:, 1], mv)
    np.add.at(cnt, pr.ravel(), 1)
    dx /= np.maximum(cnt, 1)[:, None]
    dx[held] = 0
    fl["_self_pairs"] = fl.get("_self_pairs", 0) + len(pr)
    return y + dx


def inv3(M):
    return np.linalg.inv(M)


def run(s, fl, p, frames=None, keep=()):
    n = s.count
    p0 = s.rest_local
    E, L0, f, reg, share, held, rep, rn = fl["E"], fl["L0"], fl["f"], fl["region"], fl["share"], fl["held"], fl["rep"], fl["rn"]
    deg = np.bincount(E.ravel(), minlength=n).astype(float)
    sl = np.zeros(n)
    np.add.at(sl, E[:, 0], L0)
    np.add.at(sl, E[:, 1], L0)
    meanL = np.where(deg > 0, sl / np.maximum(deg, 1), 1e9)[rep]
    dense = np.clip((0.3 - meanL) / 0.2, 0, 1) * p["dense"]
    trv = np.array([p["tr_breast"], p["tr_breast"], p["tr_butt"], p["tr_butt"], p["tr_belly"], p["tr_other"]])[np.where(reg >= 0, reg, 5)]
    L = trv * np.maximum(f, 0.1)
    fs = np.clip(f / 0.15, 0, 1)
    fs = fs * fs * (3 - 2 * fs)
    wf = 2 * np.pi * 12.0 * (p["hz"] / 12.0) ** fs
    z = 0.6 + (p["zeta"] - 0.6) * fs
    y, u = np.zeros((n, 3)), np.zeros((n, 3))
    Rp = None
    tPrev = None
    out = {}
    FR = s.frames[:frames] if frames else s.frames
    for fi, fr in enumerate(FR):
        R = fr.skin
        dt = min(max(fr.dt, 0.0), 0.05)
        N = int(np.clip(np.ceil(dt * p["sub_hz"] - 1e-3), 1, 6))
        pairs = max(1, (p["pairs"] + N - 1) // N)
        h = dt / N
        Minv = inv3(R[:, :, :3])
        down = np.array([0, 0, -1.0])
        gl = np.einsum("nij,j->ni", Minv, down)
        gl /= np.maximum(np.linalg.norm(gl, axis=1, keepdims=True), 1e-9)
        tNow = fr.swing.copy() if getattr(fr, "swing", None) is not None else np.zeros((n, 3))
        tNow[held] = 0
        for k in range(N):
            a0, a1 = k / N, (k + 1) / N
            free = ~held
            T = tNow if tPrev is None else tPrev + (tNow - tPrev) * a1
            if Rp is not None and fi > 0:
                A = Rp + (R - Rp) * a0
                B = Rp + (R - Rp) * a1
                Binv = inv3(B[:, :, :3])
                qh = np.concatenate([p0 + y, np.ones((n, 1))], 1)
                lag = np.einsum("nij,nj->ni", Binv, np.einsum("nij,nj->ni", A, qh) - np.einsum("nij,nj->ni", B, qh))
                un = np.einsum("nij,nj->ni", Binv, np.einsum("nij,nj->ni", A[:, :, :3], u))
                ok = (np.einsum("ij,ij->i", lag, lag) * N * N < 900) & free
                kl = (f * p["local"])[:, None]
                y[ok] += lag[ok] * kl[ok]
                u[ok] = u[ok] + (un[ok] - u[ok]) * kl[ok]
                y[~ok & free], u[~ok & free] = T[~ok & free], 0
            tt = T + (f * p["gravity"] / wf ** 2)[:, None] * (gl - down)
            if fi == 0 and k == 0:
                y, u = tt.copy(), np.zeros((n, 3))
            wd = wf * np.sqrt(1 - z * z)
            e_, c, sn = np.exp(-z * wf * h), np.cos(wd * h), np.sin(wd * h)
            qd = y - tt
            q2 = e_[:, None] * (qd * (c + z * wf / wd * sn)[:, None] + u * (sn / wd)[:, None])
            u = e_[:, None] * (u * (c - z * wf / wd * sn)[:, None] - qd * (wf * wf / wd * sn)[:, None])
            y = tt + q2
            y[held], u[held] = 0, 0
            y4 = y.copy()
            aq = p["squash"] / (h * h)
            for it_ in range(pairs * 2):
                # fleshSum per region
                goal = np.zeros((n, 3))
                sink = np.zeros(5)
                for g in range(5):
                    sel = reg == g
                    if not sel.any():
                        continue
                    m = share[sel]
                    X, Q = p0[sel] + y[sel], p0[sel] + T[sel]
                    M = m.sum()
                    cx, cq = (m[:, None] * X).sum(0) / M, (m[:, None] * Q).sum(0) / M
                    Am = (m[:, None] * (X - cx)).T @ (Q - cq)
                    U, _, Vt = np.linalg.svd(Am)
                    Rr = U @ Vt
                    if np.linalg.det(Rr) < 0:
                        U[:, -1] *= -1
                        Rr = U @ Vt
                    sink[g] = (m * np.einsum("ij,ij->i", y[sel] - T[sel], rn[sel])).sum() / M
                    gsel = sel  # the goal for every vertex of the region
                    goal[gsel] = (p0[gsel] + T[gsel] - cq) @ Rr.T + cx
                # fleshRelax (Jacobi)
                me = y[rep]
                d = (p0[E[:, 1]] - p0[E[:, 0]]) + y[E[:, 1]] - y[E[:, 0]]
                Ln = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
                cc = Ln - L0
                wl = 1 / np.maximum(L0, 0.05)
                kk = (wl * cc / (2 + np.where(cc > 0, 0, aq)) / Ln)[:, None] * d
                corr = np.zeros((n, 3))
                np.add.at(corr, E[:, 0], kk)
                np.add.at(corr, E[:, 1], -kk)
                lap = np.zeros((n, 3))
                np.add.at(lap, E[:, 0], wl[:, None] * (y[E[:, 1]] - T[E[:, 1]]))
                np.add.at(lap, E[:, 1], wl[:, None] * (y[E[:, 0]] - T[E[:, 0]]))
                dg = np.zeros(n)
                np.add.at(dg, E[:, 0], wl)
                np.add.at(dg, E[:, 1], wl)
                dg = np.maximum(dg, 1e-9)[:, None]
                yn = me + np.where(deg[:, None] > 0, corr / dg, 0)[rep]
                inr = reg >= 0
                mw = (p["match"] + (1 - p["match"]) * dense) * share
                yn[inr] += mw[inr, None] * (goal[inr] - (p0[inr] + yn[inr]))
                yn[inr] -= rn[inr] * (p["volume"] * share[inr] * (1 - p["densefree"] * dense[inr]) * np.minimum(sink[reg[inr]], 0))[:, None]
                yn += p["smooth"] * (np.where(deg[:, None] > 0, lap / dg, 0)[rep] - (yn - T))
                off = yn - T
                lo = np.linalg.norm(off, axis=1)
                kh = 0.5 * L
                big = lo > kh
                yn[big] = T[big] + off[big] * ((kh[big] + kh[big] * np.tanh((lo[big] - kh[big]) / kh[big])) / lo[big])[:, None]
                dn = np.einsum("ij,ij->i", yn - T, rn)
                under = dn < -p["inward"]
                yn[under] += rn[under] * ((1 - p["densefree"] * dense[under]) * (-p["inward"] - dn[under]))[:, None]
                yn[held] = T[held]
                if p["self_on"] > 0 and it_ == pairs * 2 - 1:
                    yn = self_push(p0, yn, fl, p, held)
                y = yn
            dc = y - y4
            dc -= rn * np.einsum("ij,ij->i", dc, rn)[:, None]
            u = u + dc / h
            off = y - T
            lo = np.linalg.norm(off, axis=1)
            kh = 0.5 * L
            big = lo > kh
            on = off[big] / lo[big][:, None]
            ta = np.clip((lo[big] - kh[big]) / kh[big], 0, 1)
            u[big] -= on * (np.einsum("ij,ij->i", u[big], on) * ta * ta)[:, None]
            u[held] = 0
        Rp = R
        tPrev = tNow
        out[fi] = y.copy()
    return out


def measures(s, fl, ys, w, ix, game=False):
    res = {}
    E = fl["E"]
    for side in ("L",):
        tip = (w * np.isin(ix, [BB.index(f"{side} Breast03")])).sum(1) > 0.3
        br = (w * np.isin(ix, [BB.index(f"{side} Breast0{k}") for k in (1, 2, 3)])).sum(1) > 0.3
        tt = tip[s.tris].all(1)
        offs, wob, dist, flips = [], [], [], []
        for fi, y in ys.items():
            fr = s.frames[fi]
            loc = fr.drawn_local if game else s.rest_local + y
            g, t = fr.world(loc), fr.world(s.rest_local)
            d = (g - t)[tip]
            offs.append(np.linalg.solve(fr.skin[tip, :, :3], d[..., None])[..., 0].mean(0))
            for sel, acc in ((br, wob), (tip, dist)):
                X, Q = g[sel], t[sel]
                cx, cq = X.mean(0), Q.mean(0)
                U, _, Vt = np.linalg.svd((X - cx).T @ (Q - cq))
                Rr = U @ Vt
                if np.linalg.det(Rr) < 0:
                    U[:, -1] *= -1
                    Rr = U @ Vt
                r = np.linalg.norm((Q - cq) @ Rr.T + cx - X, axis=1)
                acc.append(r.mean() if acc is wob else r.max())
            nt = np.cross(t[s.tris[tt, 1]] - t[s.tris[tt, 0]], t[s.tris[tt, 2]] - t[s.tris[tt, 0]])
            ng = np.cross(g[s.tris[tt, 1]] - g[s.tris[tt, 0]], g[s.tris[tt, 2]] - g[s.tris[tt, 0]])
            flips.append(int((np.einsum("ij,ij->i", nt, ng) < 0).sum()))
        o = np.array(offs) * CM
        o = o[len(o) // 5 :]
        # surfaces through each other: sampled frames, vertex pairs nearer than 0.1 that are apart on the surface at rest
        pen = 0
        for fi, y in list(ys.items())[::10]:
            fr = s.frames[fi]
            X = fr.drawn_local if game else s.rest_local + y
            pr = cKDTree(X).query_pairs(0.1, output_type="ndarray")
            if len(pr):
                pen += int((np.linalg.norm(s.rest_local[pr[:, 0]] - s.rest_local[pr[:, 1]], axis=1) > 1.5).sum())
        res = dict(range=o.max(0) - o.min(0), wobble=np.mean(wob) * CM, tip=np.max(dist) * CM, flips=max(flips), pen=pen)
    return res


def show(tag, m):
    r = m["range"]
    print(f"{tag:28} range side {r[0]:5.1f} front {r[1]:5.1f} up {r[2]:5.1f}   wobble {m['wobble']:.2f}   tip {m['tip']:.2f} cm, flips {m['flips']}  touching {m['pen']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="C:/OCM/capture/seq")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    root = Path(a.root)
    s = load_shape(root / "3BA")
    w, ix = weights(root / "3BA", s.count)
    p = dict(P)
    for kv in a.set:
        k, v = kv.split("=")
        p[k] = type(P[k])(float(v))
    fl = build(s, w, ix, p)
    print(f"{s.count} vertices, {fl['held'].sum()} held, regions {[int((fl['region'] == g).sum()) for g in range(5)]}")
    ys = run(s, fl, p, a.frames)
    show("game (as drawn)", measures(s, fl, ys, w, ix, game=True))
    show("replica " + " ".join(a.set), measures(s, fl, ys, w, ix))


if __name__ == "__main__":
    main()
