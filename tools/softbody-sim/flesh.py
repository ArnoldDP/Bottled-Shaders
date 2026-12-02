"""World-space flesh prototype on a capture: every vertex its own mass, edge springs, a spoke to its skinned place, self-collision.

python flesh.py [capture root] [--frames N] [--export DIR]

Per frame (the frame's dt): inertia + relative gravity predict, then Jacobi XPBD sweeps (what a GPU pass does per vertex):
  edges   stiff when stretched, soft when squashed (skin bunches instead of folding)
  spokes  each vertex to where the bones put it, compliance from its softness (the flesh under it)
  self    vertex pairs nearer than a thickness that are not near on the surface pushed apart (found once a frame: a spatial
          hash on the GPU, a k-d tree here)
Held: open-edge vertices (neck, wrists, the seams) take their skinned place. Compared against the skinned pose and what the
game drew (the current solver).
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from capture import _blocks, load_shape  # noqa: E402

SOFT = [("Breast", 1.0), ("Butt", 0.9), ("Belly", 0.75), ("Thigh", 0.5), ("Pelvis", 0.45), ("Pussy", 0.35), ("Vagina", 0.35), ("Labia", 0.35),
        ("Clit", 0.2), ("Calf", 0.25), ("UpperArm", 0.3), ("Spine", 0.2), ("Clavicle", 0.1), ("Forearm", 0.1), ("Head", 0.0), ("Neck", 0.05),
        ("Hand", 0.0), ("Finger", 0.0), ("Foot", 0.0), ("Toe", 0.0)]
# 3BA's palette as the game lists it (capture of the body, tools: boneopen.py)
BB = ("R Breast02, L Breast03, NPC L RearCalf [LrClf], L Breast02, R Breast03, L Breast01, R Breast01, NPC L FrontThigh, NPC R FrontThigh, NPC R RearCalf [RrClf], "
      "NPC Spine [Spn0], NPC Spine1 [Spn1], NPC Spine2 [Spn2], NPC L Clavicle [LClv], NPC L UpperArm [LUar], NPC L Forearm [LLar], NPC L ForearmTwist1 [LLt1], "
      "NPC L Hand [LHnd], NPC L ForearmTwist2 [LLt2], NPC L UpperarmTwist1 [LUt1], NPC L UpperarmTwist2 [LUt2], NPC R Clavicle [RClv], NPC R UpperArm [RUar], "
      "NPC R Forearm [RLar], NPC R Hand [RHnd], NPC R ForearmTwist2 [RLt2], NPC R ForearmTwist1 [RLt1], NPC R UpperarmTwist1 [RUt1], NPC R UpperarmTwist2 [RUt2], "
      "NPC Pelvis [Pelv], NPC R Thigh [RThg], NPC R Calf [RClf], NPC R Foot [Rft ], NPC L Thigh [LThg], NPC L Calf [LClf], NPC L Foot [Lft ], NPC L Pussy02, "
      "Clitoral1, VaginaB1, NPC R Pussy02, NPC LB Anus2, NPC L Butt, NPC R Butt, NPC L RearThigh, NPC R RearThigh, NPC RB Anus2, NPC RT Anus2, NPC LT Anus2, "
      "NPC Belly").split(", ")


def soft_of(name: str) -> float:
    for k, s in SOFT:
        if k in name:
            return s
    return 0.1


def weights(folder: Path, count: int):
    raw = (folder / "static.bin").read_bytes()
    _, c, st, sk = struct.unpack_from("<4I", raw)
    a = np.frombuffer(_blocks(raw, 16)[0], np.uint8)[: c * st].reshape(c, st)
    w = a[:, sk : sk + 8].copy().view(np.float16).astype(float)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    return w, a[:, sk + 8 : sk + 12].astype(int)


def edges_of(tris):
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    return u, u[cnt == 1]


def smooth(vals, E, n, rounds):
    deg = np.bincount(E.ravel(), minlength=n).astype(float)
    for _ in range(rounds):
        acc = np.zeros(n)
        np.add.at(acc, E[:, 0], vals[E[:, 1]])
        np.add.at(acc, E[:, 1], vals[E[:, 0]])
        vals = 0.5 * vals + 0.5 * acc / np.maximum(deg, 1)
    return vals


def normals(X, tris):
    fn = np.cross(X[tris[:, 1]] - X[tris[:, 0]], X[tris[:, 2]] - X[tris[:, 0]])
    return fn


def run(root: Path, frames: int | None, export: Path | None, args):
    s = load_shape(root / "3BA")
    n = s.count
    # weld by place: UV seams split vertices (the areola's rim among them); copies are one vertex to the sim
    tree0 = cKDTree(s.rest_local)
    dup = np.array(sorted(tree0.query_pairs(1e-3)), dtype=int).reshape(-1, 2)
    rep = np.arange(n)
    for a_, b_ in dup:
        ra, rb = rep[a_], rep[b_]
        while rep[ra] != ra: ra = rep[ra]
        while rep[rb] != rb: rb = rep[rb]
        rep[max(ra, rb)] = min(ra, rb)
    for i in range(n):
        r = i
        while rep[r] != r: r = rep[r]
        rep[i] = r
    E, open_e = edges_of(rep[s.tris])
    E = E[E[:, 0] != E[:, 1]]
    held = np.zeros(n, bool)
    held[open_e.ravel()] = True
    w, ix = weights(root / "3BA", n)
    soft_b = np.array([soft_of(b) for b in BB])
    soft = (w * soft_b[ix]).sum(1)
    soft = smooth(soft, E, n, args.soft_rounds)  # wide: neighbours bouncing at different rates drift out of step and fold
    # a cantilever: how far a vertex moves grows with how far along the skin it is from firm flesh (the chest wall, the hip),
    # not a step at the soft region's edge (that sheared a ring round the areola into a ridge)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    Le = np.linalg.norm(s.rest_local[E[:, 0]] - s.rest_local[E[:, 1]], axis=1) + 1e-6
    Gm = coo_matrix((np.concatenate([Le, Le]), (np.concatenate([E[:, 0], E[:, 1]]), np.concatenate([E[:, 1], E[:, 0]]))), shape=(n, n)).tocsr()
    src = np.where(soft < args.firm)[0]
    G2 = Gm.copy().tolil(); G2.resize(n + 1, n + 1); G2[n, src] = 1e-6; G2 = G2.tocsr()
    dist = dijkstra(G2, directed=True, indices=n)[:n]
    # and eased into the pinned borders (neck, wrists, the seams to other meshes): free flesh pulling on a pinned row tore its tiny edges
    G3 = Gm.copy().tolil(); G3.resize(n + 1, n + 1); G3[n, np.where(held)[0]] = 1e-6; G3 = G3.tocsr()
    dh = dijkstra(G3, directed=True, indices=n)[:n]
    f = np.clip(soft / 0.75, 0, 1) * np.clip(dist / args.reach, 0, 1) * np.clip(dh / args.border, 0, 1) ** 2
    freq = 12.0 * (args.f_soft / 12.0) ** f  # spoke frequency, Hz: geometric (soft spots stay low); skin shared with the spine still counts as soft
    k_spoke = (2 * np.pi * freq) ** 2
    zeta = 0.6 + (args.z_soft - 0.6) * f
    # shape matching regions: each breast, buttock, the belly. Membership: the region's bone weights, smoothed, times the softness
    REG = [["L Breast01", "L Breast02", "L Breast03"], ["R Breast01", "R Breast02", "R Breast03"], ["NPC L Butt"], ["NPC R Butt"], ["NPC Belly"]]
    member = []
    for names in REG:
        wr = (w * np.isin(ix, [BB.index(b) for b in names if b in BB])).sum(1)
        member.append(np.clip(smooth(wr, E, n, 20) * 1.5, 0, 1) * f)
    L0 = np.linalg.norm(s.rest_local[E[:, 0]] - s.rest_local[E[:, 1]], axis=1)
    # self-collision: the surface's own neighbours (within 2 rings, or near at rest along it) never collide
    thick = args.thick
    FR = s.frames[: frames] if frames else s.frames
    x = FR[0].world(s.rest_local)
    v = np.zeros_like(x)
    deg = np.bincount(E.ravel(), minlength=n).astype(float)
    down_rest = np.tile([0.0, 0.0, -1.0], (n, 1))
    stats = {"flip_sim": 0, "flip_game": 0, "pen_sim": 0, "pen_tgt": 0, "pen_game": 0, "edge_max": [], "edge_q99": [], "breast_off": [], "game_breast_off": []}
    br = (w * np.isin(ix, [i for i, b in enumerate(BB) if "Breast" in b])).sum(1) > 0.5
    ntris = len(s.tris)
    print("breast softness mean %.2f min %.2f, freq mean %.2f" % (f[br].mean(), f[br].min(), freq[br].mean()))
    for fi, fr in enumerate(FR):
        dt = min(max(fr.dt, 1e-3), 0.05)
        tgt = fr.world(s.rest_local)
        # relative gravity: the rest mesh already hangs as modelled standing; only the turn away from that pulls
        g_now = fr.rot(down_rest)
        g_now /= np.linalg.norm(g_now, axis=1, keepdims=True) + 1e-12
        g_eff = args.gravity * (np.array([0, 0, -1.0]) - g_now)
        sub = args.substeps
        h = dt / sub
        for _ in range(sub):
            v *= np.exp(-2 * zeta * 2 * np.pi * freq * h)[:, None]
            v += g_eff * h * f[:, None]
            xp = x.copy()
            x = x + v * h
            # self-collision pairs once per substep
            pairs = np.empty((0, 2), int)
            if thick > 0:
                tr = cKDTree(x)
                pairs = np.array(sorted(tr.query_pairs(thick)), dtype=int).reshape(-1, 2)
                if len(pairs):
                    rd = np.linalg.norm(tgt[pairs[:, 0]] - tgt[pairs[:, 1]], axis=1)
                    restd = np.linalg.norm(s.rest_local[pairs[:, 0]] - s.rest_local[pairs[:, 1]], axis=1)
                    keep = restd > 3 * thick  # far apart along the body at rest: two surfaces meeting
                    pairs, rd = pairs[keep], rd[keep]
                    pdist = np.minimum(thick, rd)  # never push apart more than the bones hold them
            alpha_s = 1.0 / (k_spoke * h * h)
            lam_s = np.zeros_like(x)
            for it_ in range(args.iters):
                dx = np.zeros_like(x)
                cnt = np.zeros(n)
                # edges
                d = x[E[:, 1]] - x[E[:, 0]]
                L = np.linalg.norm(d, axis=1) + 1e-12
                c = L - L0
                a = np.where(c > 0, args.a_stretch, args.a_squash) / (h * h)
                lam = c / (2 + a)
                corr = (lam / L)[:, None] * d
                np.add.at(dx, E[:, 0], corr)
                np.add.at(dx, E[:, 1], -corr)
                np.add.at(cnt, E[:, 0], 1)
                np.add.at(cnt, E[:, 1], 1)
                # self
                if thick > 0 and len(pairs):
                    d = x[pairs[:, 1]] - x[pairs[:, 0]]
                    L = np.linalg.norm(d, axis=1) + 1e-12
                    c = np.minimum(L - pdist, 0)
                    corr = (0.5 * c / L)[:, None] * d
                    np.add.at(dx, pairs[:, 0], corr)
                    np.add.at(dx, pairs[:, 1], -corr)
                    np.add.at(cnt, pairs.ravel(), (c < 0).repeat(2) * 1.0)
                x = x + args.omega * dx / np.maximum(cnt, 1)[:, None]
                # shape matching: each region to the best rigid fit of its skinned shape (it moves as one mass, its gradient spread)
                if args.sm > 0 and (not args.sm_once or it_ == 0):
                    for mw in member:
                        sel = mw > 0.02
                        m = mw[sel]
                        X, Q = x[sel], tgt[sel]
                        cx, cq = (m[:, None] * X).sum(0) / m.sum(), (m[:, None] * Q).sum(0) / m.sum()
                        A = ((m[:, None] * (X - cx)).T @ (Q - cq))
                        U, _, Vt = np.linalg.svd(A)
                        R = U @ Vt
                        if np.linalg.det(R) < 0:
                            U[:, -1] *= -1
                            R = U @ Vt
                        goal = (Q - cq) @ R.T + cx
                        x[sel] += (args.sm * m)[:, None] * (goal - X)
                # bending, cheaply: each vertex's offset from its skinned place toward its neighbours' (keeps tiny triangles from folding)
                if args.smooth > 0:
                    o = x - tgt
                    acc = np.zeros_like(x)
                    np.add.at(acc, E[:, 0], o[E[:, 1]])
                    np.add.at(acc, E[:, 1], o[E[:, 0]])
                    x = x + args.smooth * (acc / np.maximum(deg, 1)[:, None] - o)
                # spokes (own constraint per vertex, after the shared ones)
                dl = ((tgt - x) - alpha_s[:, None] * lam_s) / (1 + alpha_s)[:, None]  # XPBD: its force accumulated over the sweeps
                lam_s += dl
                x = x + dl  # XPBD zero-length, unit mass
                x[held] = tgt[held]
                x = x[rep]  # the copies take their representative's place
            v = (x - xp) / h
        # metrics
        gw = fr.world(fr.drawn_local)
        nt, ns, ng = normals(tgt, s.tris), normals(x, s.tris), normals(gw, s.tris)
        fl = np.einsum("ij,ij->i", nt, ns) < 0
        stats["flip_sim"] += int(fl.sum())
        if fi == len(FR) - 1 and fl.any():
            top = ix[np.arange(n), w.argmax(1)]
            bc = np.bincount(top[s.tris[fl, 0]], minlength=len(BB))
            print('flips by bone', [(BB[i], int(bc[i])) for i in np.argsort(bc)[-6:][::-1] if bc[i]])
            aa = np.linalg.norm(nt, axis=1)[fl]; print('flipped tri area median %.4f vs all %.4f' % (np.median(aa), np.median(np.linalg.norm(nt, axis=1))))
        stats["flip_game"] += int((np.einsum("ij,ij->i", nt, ng) < 0).sum())
        er = np.linalg.norm(x[E[:, 1]] - x[E[:, 0]], axis=1) / (np.linalg.norm(tgt[E[:, 1]] - tgt[E[:, 0]], axis=1) + 1e-9)  # against the skinned pose (skinning itself stretches some)
        stats["edge_max"].append(er.max())
        if fi == len(FR) - 1:
            worst = np.argsort(er)[-5:]
            print('worst edges', [(tuple(E[i]), round(er[i], 1), round(L0[i], 3), bool(held[E[i]].any()), round(f[E[i]].mean(), 2)) for i in worst])
        stats["edge_q99"].append(np.quantile(er, 0.999))
        stats["breast_off"].append((x - tgt)[br].mean(0))
        stats["game_breast_off"].append((gw - tgt)[br].mean(0))
        if fi % 10 == 0:
            for key, X in (("pen_sim", x), ("pen_tgt", tgt), ("pen_game", gw)):
                tr = cKDTree(X)
                p = np.array(sorted(tr.query_pairs(0.05)), dtype=int).reshape(-1, 2)
                if len(p):
                    restd = np.linalg.norm(s.rest_local[p[:, 0]] - s.rest_local[p[:, 1]], axis=1)
                    stats[key] += int((restd > 1.0).sum())
        if export is not None and fi in args.export_frames:
            export.mkdir(parents=True, exist_ok=True)
            for tag, X in (("sim", x), ("game", gw), ("tgt", tgt)):
                with open(export / f"{tag}_f{fi:04}.obj", "w") as fo:
                    fo.write("".join(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n" for p in X))
                    fo.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in s.tris))
    nf = len(FR)
    print(f"frames {nf}  vertices {n}  triangles {ntris}  held {held.sum()}  seam copies {len(dup)}")
    print(f"flipped triangles per frame: sim {stats['flip_sim'] / nf:.1f}   game {stats['flip_game'] / nf:.1f}")
    print(f"edge stretch: sim max {np.max(stats['edge_max']):.2f}  99.9% {np.mean(stats['edge_q99']):.2f}")
    print(f"surfaces touching (<0.05, sampled): sim {stats['pen_sim']}  skinned {stats['pen_tgt']}  game {stats['pen_game']}")
    bo, gbo = np.array(stats["breast_off"]), np.array(stats["game_breast_off"])
    sw = lambda o: (np.linalg.norm(o.mean(0)), np.linalg.norm(o - o.mean(0), axis=1).mean(), np.linalg.norm(o - o.mean(0), axis=1).max())
    print("breast mass vs skinned: sag, then the swing about it (mean, max): sim %.2f | %.2f %.2f   game %.2f | %.2f %.2f" % (*sw(bo), *sw(gbo)))
    print("sim swing over time:", " ".join(f"{a:.1f}" for a in np.linalg.norm(bo - bo.mean(0), axis=1)[::4]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="C:/OCM/capture/seq")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--export", default=None)
    ap.add_argument("--export-frames", type=lambda t: [int(a) for a in t.split(",")], default=[40, 75, 110])
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--substeps", type=int, default=1)
    ap.add_argument("--smooth", type=float, default=0.3)
    ap.add_argument("--sm", type=float, default=0.5)
    ap.add_argument("--sm-once", dest="sm_once", action="store_true")
    ap.add_argument("--border", type=float, default=3.0)
    ap.add_argument("--firm", type=float, default=0.3)
    ap.add_argument("--reach", type=float, default=8.0)
    ap.add_argument("--soft-rounds", dest="soft_rounds", type=int, default=60)
    ap.add_argument("--omega", type=float, default=1.0)
    ap.add_argument("--thick", type=float, default=0.4)
    ap.add_argument("--gravity", type=float, default=420.0)
    ap.add_argument("--f-soft", dest="f_soft", type=float, default=2.6)
    ap.add_argument("--z-soft", dest="z_soft", type=float, default=0.15)
    ap.add_argument("--a-stretch", dest="a_stretch", type=float, default=0.0)
    ap.add_argument("--a-squash", dest="a_squash", type=float, default=1e-3)
    a = ap.parse_args()
    run(Path(a.root), a.frames, Path(a.export) if a.export else None, a)
