"""A quick soft body after the plain per-vertex design (spec sheet, clean room): every vertex a damped spring toward its animated place,
solved exactly, then one pass each of edge lengths, shape matching per cluster, volume per area, smoothing, collider contact (dent, grip),
a travel limit. No cage, no cut. Run in the shapes' own space on a capture, only round the opening (the rest stays as the game draws it),
to see whether the lattice earns its cost.

  python tools/softbody-sim/spec.py [--frames 60 75 90] [--out build/softbody-sim/spec]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import hinge  # noqa: E402
import methods  # noqa: E402
import sim  # noqa: E402
import subdiv  # noqa: E402
from capture import load  # noqa: E402


class P:
    freq = 4.0      # Hz, the spring ("bounce speed")
    zeta = 0.6      # damping ratio ("settling")
    sub = 4         # substeps a frame
    k_edge = 0.8
    k_shape = 0.3
    k_vol = 0.2
    k_smooth = 0.3
    dent = 0.15     # 0 hard contact, 1 none
    grip = 0.3      # tangential slip removed while in contact
    travel = 4.0    # most a vertex may leave its target
    cell = 1.5      # cluster size
    tuck = 1.0      # the slit's edges in by this x their move (hides the triangles across it)
    reach = 14.0    # simulated round the opening; the rest is the target


def spring_step(w, z, dt):
    """the exact update of y'' = -w^2 y - 2 z w y' over dt: a 2x2 matrix for (y, v), same for every vertex"""
    A = np.array([[0, 1], [-w * w, -2 * z * w]])
    ev, V = np.linalg.eig(A)
    return np.real(V @ np.diag(np.exp(ev * dt)) @ np.linalg.inv(V))


def merge(body, vag):
    """one mesh: the vagina's welded edge onto the body, and duplicate positions (uv seams) into one"""
    n = body.count
    idx = np.concatenate([np.arange(n), n + np.arange(vag.count)])
    w = vag.weld
    idx[n:][w >= 0] = w[w >= 0]
    pos = np.concatenate([body.rest_local, vag.rest_local])
    key = np.round(pos[idx] * 1e4).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    m = inv.reshape(-1)  # original vertex -> merged
    tris = np.concatenate([m[body.tris], m[n + vag.tris]])
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
    return m, len(first), tris


def run(a):
    S = load(Path("C:/OCM/capture/seq"))
    body, vag = S["3BA"], S["3BA_Vagina"]
    n = body.count
    m, N, tris = merge(body, vag)
    rest = np.zeros((N, 3))
    rest[m] = np.concatenate([body.rest_local, vag.rest_local])
    # where to simulate: round the opening, at rest
    reg = body.opening[:, 2, 2] > 0
    cen = body.rest_local[reg].mean(0)
    act = np.linalg.norm(rest - cen, axis=1) < P.reach
    ai = np.nonzero(act)[0]
    E = np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    E = E[act[E].all(1)]
    # which side of the slit (opened vertices only): edges across it carry no length, no smoothing, and no cluster spans it, so the two
    # sides part freely and only their springs (the opening's target) and contact place them. Kept, the inner lips' crossing triangles
    # were pulled back over the shaft's face
    side = np.zeros(N)
    for sh, off in ((body, 0), (vag, n)):
        op = sh.opening
        side[m[off:off + sh.count]] = np.where(op[:, 2, 2] > 0, np.sign(op[:, 1, 3]), 0)
    cross = side[E[:, 0]] * side[E[:, 1]] < 0
    print(f"{cross.sum()} edges cross the slit, freed")
    E = E[~cross]
    L0 = np.linalg.norm(rest[E[:, 0]] - rest[E[:, 1]], axis=1)
    deg = np.bincount(E.ravel(), minlength=N).astype(float)
    nrm0 = sim.normals(rest, tris)
    # clusters: a grid of cells over the active vertices
    ck = np.concatenate([np.floor(rest[ai] / P.cell).astype(np.int64), side[ai, None].astype(np.int64)], axis=1)  # a side each
    _, cl = np.unique(ck, axis=0, return_inverse=True)
    cl = cl.reshape(-1)
    clusters = [ai[cl == c] for c in range(cl.max() + 1)]
    clusters = [c for c in clusters if len(c) >= 4]
    # areas: the body's vertices by their heaviest bone, the vagina one area
    import struct
    raw = (Path("C:/OCM/capture/seq/3BA") / "static.bin").read_bytes()
    _, _, st, sa = struct.unpack_from("<4I", raw, 0)
    from capture import _blocks
    vb = np.frombuffer(_blocks(raw, 16)[0], np.uint8)[: n * st].reshape(n, st)
    wts = vb[:, sa:sa + 8].copy().view(np.float16).astype(float)
    bones = vb[:, sa + 8:sa + 12]
    area = np.full(N, 255)
    area[m[:n]] = bones[np.arange(n), np.argmax(wts, 1)]
    area[m[n:]] = 254
    near_open = np.linalg.norm(rest[ai] - cen, axis=1) < 7
    print(f"merged {N} vertices, {len(ai)} simulated, {len(E)} edges, {len(clusters)} clusters, {len(np.unique(area[ai]))} areas")

    x = rest.copy()
    v = np.zeros_like(x)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w = 2 * np.pi * P.freq
    t_all = 0.0
    for fi in range(max(a.frames) + 1):
        fb, fv = body.frames[fi], vag.frames[fi]
        dt = max(fb.dt, 1e-3)
        rb, rv = fb.world(body.rest_local), fv.world(vag.rest_local)
        # the opening's target (the smooth push-aside), turned back into the shapes' own space
        # outward: the body's normals round the opening, on average (world)
        nbw = sim.normals(rb, body.tris)
        cw = rb[reg].mean(0)
        ow = nbw[np.linalg.norm(rb[body.tris].mean(1) - cw, axis=1) < 4].mean(0)
        ow /= np.linalg.norm(ow)
        hb = hinge.hinge(body, fb, rb, np.tile(ow, (n, 1)), 2.0, tuck=P.tuck)
        hv = hinge.hinge(vag, fv, rv, np.tile(ow, (vag.count, 1)), 2.0, tuck=P.tuck)
        tb = body.rest_local + np.einsum("nij,nj->ni", np.linalg.inv(fb.skin[:, :, :3]), hb - rb)
        tv = vag.rest_local + np.einsum("nij,nj->ni", np.linalg.inv(fv.skin[:, :, :3]), hv - rv)
        T = rest.copy()
        T[m[:n]] = tb
        T[m[n:]] = tv
        # colliders into the shapes' space: one rigid fit of the opening's skin (hinge.py)
        sel = np.linalg.norm(rb - rb[reg].mean(0), axis=1) < 6
        X, Y = rb[sel], body.rest_local[sel]
        xm, ym = X.mean(0), Y.mean(0)
        U, Sg, Vt = np.linalg.svd((Y - ym).T @ (X - xm))
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        Rk = U @ D @ Vt
        sk = (Sg * np.diag(D)).sum() / ((X - xm) ** 2).sum()
        caps = [((c.a - xm) @ Rk.T * sk + ym, (c.b - xm) @ Rk.T * sk + ym, c.ra * sk, c.rb * sk) for ch in fb.shafts for c in ch]
        T0 = T.copy()
        # volume per area, from last frame's state into this frame's target (once a frame; applied to the vertices every substep it
        # ran away to the travel limit): what is pressed in goes out along the normals of the rest of the area
        dn = np.einsum("ni,ni->n", x[ai] - T0[ai], nrm0[ai])
        for ar in np.unique(area[ai]):
            s = area[ai] == ar
            pin = -np.minimum(dn, 0) * s
            inward = pin.sum()
            if inward <= 1e-6:
                continue
            # out round the pressed spot, falling off with distance (a flat share to every other vertex of the area stepped at the
            # pressed spot's edge: 1330 folds over 120 deg against 35 without the pass)
            pc = (rest[ai] * pin[:, None]).sum(0) / inward
            wv = s * np.exp(-np.sum((rest[ai] - pc) ** 2, axis=1) / 36.0) * (1 - np.clip(pin / 0.2, 0, 1))
            if wv.sum() > 1e-9:
                T[ai] += nrm0[ai] * (P.k_vol * inward * wv / wv.sum())[:, None]
        t0 = time.perf_counter()
        h = dt / P.sub
        M = spring_step(w, P.zeta, h)
        for _ in range(P.sub):
            prev = x.copy()
            y = x[ai] - T[ai]
            y2 = M[0, 0] * y + M[0, 1] * v[ai]
            v[ai] = M[1, 0] * y + M[1, 1] * v[ai]
            x[ai] = T[ai] + y2
            # edge lengths
            d = x[E[:, 1]] - x[E[:, 0]]
            l = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
            c = (0.5 * P.k_edge * (l - L0) / l)[:, None] * d
            acc = np.zeros_like(x)
            np.add.at(acc, E[:, 0], c)
            np.add.at(acc, E[:, 1], -c)
            x[ai] += acc[ai] / np.maximum(deg[ai], 1)[:, None]
            # shape matching per cluster
            for cidx in clusters:
                p, q = x[cidx], rest[cidx]
                pm, qm = p.mean(0), q.mean(0)
                U_, _, Vt_ = np.linalg.svd((p - pm).T @ (q - qm))
                R_ = U_ @ np.diag([1, 1, np.sign(np.linalg.det(U_ @ Vt_))]) @ Vt_
                g = (q - qm) @ R_.T + pm
                x[cidx] += P.k_shape * (g - p)
            # smoothing of the displacement
            dd = x - T
            acc = np.zeros_like(x)
            np.add.at(acc, E[:, 0], dd[E[:, 1]])
            np.add.at(acc, E[:, 1], dd[E[:, 0]])
            avg = acc[ai] / np.maximum(deg[ai], 1)[:, None]
            x[ai] = T[ai] + (1 - P.k_smooth) * dd[ai] + P.k_smooth * avg
            # contact
            for ca, cb, ra, rb_ in caps:
                ab = cb - ca
                tt = np.clip(((x[ai] - ca) @ ab) / max(ab @ ab, 1e-9), 0, 1)
                qq = ca + tt[:, None] * ab
                r = ra + (rb_ - ra) * tt
                dv = x[ai] - qq
                dl = np.maximum(np.linalg.norm(dv, axis=1), 1e-9)
                hit = (dl < r) & near_open  # only round the opening: the unposed thighs sit where the posed shaft runs
                if hit.any():
                    nn = dv[hit] / dl[hit, None]
                    k = ai[hit]
                    x[k] += nn * ((r[hit] - dl[hit]) * (1 - P.dent))[:, None]
                    mv = x[k] - prev[k]
                    tan = mv - nn * np.einsum("ni,ni->n", mv, nn)[:, None]
                    x[k] -= P.grip * tan
            # travel limit
            dd = x[ai] - T[ai]
            dl = np.linalg.norm(dd, axis=1)
            over = dl > P.travel
            x[ai[over]] = T[ai[over]] + dd[over] * (P.travel / dl[over])[:, None]
            v[ai] = (x[ai] - prev[ai]) / h
        t_all += time.perf_counter() - t0
        if fi in a.frames:
            pb, pv = x[m[:n]], x[m[n:]]
            keep = np.linalg.norm(body.rest_local - cen, axis=1) < 14
            subdiv.write_obj(out / f"body_spec_{fi}.obj", *hinge_crop(pb, body.tris, keep))
            subdiv.write_obj(out / f"vag_spec_{fi}.obj", pv, vag.tris)
            subdiv.write_obj(out / f"body_game_{fi}.obj", *hinge_crop(fb.drawn_local, body.tris, keep))
            subdiv.write_obj(out / f"vag_game_{fi}.obj", fv.drawn_local, vag.tris)
            sim.capsule_obj(out / f"shaft_{fi}.obj", [[methods_cap(*cc) for cc in caps]])
            (out / f"cam_{fi}.txt").write_text(" ".join(map(str, list(cen) + [0, -0.2, -1.0])))
            print(f"frame {fi}: {1000 * t_all / (fi + 1):.1f} ms a frame (numpy, {len(ai)} vertices)")


def hinge_crop(p, t, keep):
    idx = np.full(len(p), -1)
    sel = np.nonzero(keep)[0]
    idx[sel] = np.arange(len(sel))
    return p[sel], idx[t[keep[t].all(1)]]


def methods_cap(a, b, ra, rb):
    from capture import Capsule
    return Capsule(a, b, ra, rb)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="+", default=[60, 75, 90])
    ap.add_argument("--out", default="E:/bottled shaders/build/softbody-sim/spec")
    run(ap.parse_args())
