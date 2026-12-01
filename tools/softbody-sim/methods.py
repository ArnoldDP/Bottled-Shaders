"""Ways of opening the vagina round a shaft, run offline on a capture's frames.

Each method takes the shape, the frame and its rest world positions (skinned, nothing of ours applied) and returns
world positions. `game` is what the game drew; the others are candidates to compare against it.
"""
from __future__ import annotations

import numpy as np

from capture import Frame, Shape


def game(shape: Shape, frame: Frame, rest_w: np.ndarray, body: Shape | None = None) -> np.ndarray:
    return frame.world(frame.drawn_local)


def rest(shape: Shape, frame: Frame, rest_w: np.ndarray, body: Shape | None = None) -> np.ndarray:
    return rest_w


def _nearest_on_shafts(cr: np.ndarray, frame: Frame):
    """per point: the nearest place on any shaft (a round tip ahead of its end), its distance, the radius there and
    the radius before the tip trims it (as the shader's openOf finds them)"""
    n = len(cr)
    best = np.full(n, 1e9)
    q = np.zeros((n, 3))
    R = np.zeros(n)
    R0 = np.ones(n)
    for chain in frame.shafts:
        for k, c in enumerate(chain):
            ab = c.b - c.a
            L2 = max(float(ab @ ab), 1e-6)
            tr = (cr - c.a) @ ab / L2
            t = np.clip(tr, 0, 1)
            ahead = np.zeros(n)
            if k == 0:
                ahead = np.where(tr < 0, -tr, ahead)
            if k == len(chain) - 1:
                ahead = np.where(tr > 1, tr - 1, ahead)
            ahead = ahead * np.sqrt(L2)
            qq = c.a + ab * np.where(ahead > 0, tr, t)[:, None]
            dq = np.linalg.norm(qq - cr, axis=1)
            r = (c.ra + (c.rb - c.ra) * t) * 0.85 + 0.25
            better = dq + ahead < best
            best = np.where(better, dq + ahead, best)
            q[better] = qq[better]
            R0 = np.where(better, r, R0)
            R = np.where(better, np.sqrt(np.maximum(r * r - ahead * ahead, 0)), R)
    return q, best, R, R0


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def teardrop(shape: Shape, frame: Frame, rest_w: np.ndarray, body: Shape | None = None) -> np.ndarray:
    """the shader's openOf on its own: the slit unzipped into a teardrop round the shaft, measured from the rest
    middle line. No cage, no smoothing, no hug: what the map alone does"""
    if shape.opening is None:
        return rest_w
    A, B, H = shape.opening[:, 0], shape.opening[:, 1], shape.opening[:, 2]
    sa, sb = frame.rot(A[:, :3]), frame.rot(B[:, :3])
    cr = rest_w - sa * A[:, 3:4] - sb * B[:, 3:4]
    q, best, R, R0 = _nearest_on_shafts(cr, frame)
    gate = (1 - _smoothstep(R0 + 0.25, R0 + 1.5, best)) * (best < 1e8)
    a0 = np.einsum("ni,ni->n", q - cr, sa)
    b0 = np.einsum("ni,ni->n", q - cr, sb)
    da = A[:, 3] - a0
    x = np.abs(da)
    D = np.where(da >= 0, np.maximum(H[:, 0] - a0, R + 0.25), np.maximum(H[:, 1] + a0, R + 0.25))
    xt = R * R / D
    ht = R * np.sqrt(np.maximum(1 - R * R / (D * D), 0))
    hw = np.where(x <= xt, np.sqrt(np.maximum(R * R - x * x, 0)), ht * np.clip((D - x) / np.maximum(D - xt, 1e-3), 0, 1))
    bb = B[:, 3]
    ab_ = np.abs(bb)
    Lo = np.maximum(3.0, 2.5 * hw)
    nb = np.where(ab_ < Lo, ab_ + hw * (1 - ab_ / Lo), ab_)
    move = (np.where(bb >= 0, nb, -nb) + b0 * np.clip(1 - ab_ / Lo, 0, 1) - bb) * gate * H[:, 2] * (R > 0)
    return rest_w + sb * move[:, None]


def _section(shape: Shape, frame: Frame, rest_w: np.ndarray):
    """each vertex's place in the canal's cross-section, relative to the shaft there: (along the slit, across it), the
    slit's axes in the world, the shaft's radius and the gate (how much the shaft is at this vertex's place in the canal)"""
    A, B, H = shape.opening[:, 0], shape.opening[:, 1], shape.opening[:, 2]
    sa, sb = frame.rot(A[:, :3]), frame.rot(B[:, :3])
    cr = rest_w - sa * A[:, 3:4] - sb * B[:, 3:4]
    q, best, R, R0 = _nearest_on_shafts(cr, frame)
    gate = (1 - _smoothstep(R0 + 0.25, R0 + 1.5, best)) * (best < 1e8) * H[:, 2] * (R > 0)
    a0 = np.einsum("ni,ni->n", q - cr, sa)
    b0 = np.einsum("ni,ni->n", q - cr, sb)
    return A, B, H, sa, sb, a0, b0, R, gate


def ring(shape: Shape, frame: Frame, rest_w: np.ndarray, body: Shape | None = None, zip_: bool = True) -> np.ndarray:
    """opened round the shaft as a ring: in the cross-section, every point moves straight away from the shaft's middle,
    r -> sqrt(r^2 + R^2 f(r)), f fading 1 -> 0 from R out to L (L >= 1.75 R keeps it one to one). Continuous everywhere but
    the single point on the shaft's axis: the vestibule's floor, one sheet across the slit, becomes a funnel onto the shaft
    instead of being torn down the middle. Then (zip_) the lips past the shaft along the slit part a little further, the
    teardrop's taper to each end, eased in from the slit's middle so the floor there stays whole"""
    if shape.opening is None:
        return rest_w
    A, B, H, sa, sb, a0, b0, R, gate = _section(shape, frame, rest_w)
    pa, pb = A[:, 3] - a0, B[:, 3] - b0
    r = np.hypot(pa, pb)
    L = np.maximum(3.0, 2.5 * R)
    r2 = np.sqrt(r * r + R * R * (1 - _smoothstep(R, L, r)))
    k = np.where(r > 1e-5, r2 / np.maximum(r, 1e-5), 1.0)
    da, db = pa * (k - 1), pb * (k - 1)
    if zip_:
        x = np.abs(pa)
        D = np.where(pa >= 0, np.maximum(H[:, 0] - a0, R + 0.25), np.maximum(H[:, 1] + a0, R + 0.25))
        xt = R * R / D
        ht = R * np.sqrt(np.maximum(1 - R * R / (D * D), 0))
        hz = np.where(x > xt, ht * np.clip((D - x) / np.maximum(D - xt, 1e-3), 0, 1), 0.0)
        # what the ring already parts there, taken off: the zip only adds the rest of the taper
        have = np.abs(pb * k) - np.abs(pb)
        bb = np.abs(B[:, 3])
        Lo = np.maximum(3.0, 2.5 * hz)
        extra = np.maximum(hz * (1 - np.minimum(bb / Lo, 1)) - np.maximum(have, 0), 0) * _smoothstep(0.0, 0.35, bb) * _smoothstep(R, R + 1.0, x)
        db += np.sign(B[:, 3]) * extra
    move = (sa * da[:, None] + sb * db[:, None]) * gate[:, None]
    return rest_w + move


def _axis_nearest(p: np.ndarray, frame: Frame):
    """per point: its nearest place on the shafts' axes (a round tip ahead of an end), the axis direction there, the
    radius there (trimmed past the tip) and the distance (the tip's overhang added)"""
    n = len(p)
    best = np.full(n, 1e9)
    q = np.zeros((n, 3))
    ax = np.zeros((n, 3))
    R = np.zeros(n)
    for chain in frame.shafts:
        for k, c in enumerate(chain):
            ab = c.b - c.a
            L2 = max(float(ab @ ab), 1e-6)
            tr = (p - c.a) @ ab / L2
            t = np.clip(tr, 0, 1)
            ahead = np.zeros(n)
            if k == 0:
                ahead = np.where(tr < 0, -tr, ahead)
            if k == len(chain) - 1:
                ahead = np.where(tr > 1, tr - 1, ahead)
            ahead = ahead * np.sqrt(L2)
            qq = c.a + ab * t[:, None]
            dq = np.linalg.norm(p - qq, axis=1)
            r = (c.ra + (c.rb - c.ra) * t) * 0.85 + 0.25
            better = dq < best
            best = np.where(better, dq, best)
            q[better] = qq[better]
            ax[better] = ab / np.sqrt(L2)
            R = np.where(better, np.sqrt(np.maximum(r * r - ahead * ahead, 0)), R)
    return q, ax, R, best


def ring3d(shape: Shape, frame: Frame, rest_w: np.ndarray, body: Shape | None = None) -> np.ndarray:
    """the ring about the shaft's own axis, one smooth field in 3D: r -> sqrt(r^2 + R^2 f(r)) away from the axis line, so
    neighbours can't cross (its Jacobian is positive everywhere off the axis). The canal coordinates only gate it (how much
    the shaft is at this place in the canal) and give the lips past the shaft their teardrop parting"""
    if shape.opening is None:
        return rest_w
    A, B, H, sa, sb, a0, b0, Rc, gate = _section(shape, frame, rest_w)
    q, ax, R, _ = _axis_nearest(rest_w, frame)
    v = rest_w - q
    v -= ax * np.einsum("ni,ni->n", v, ax)[:, None]
    r = np.linalg.norm(v, axis=1)
    L = np.maximum(3.0, 2.5 * R)
    r2 = np.sqrt(r * r + R * R * (1 - _smoothstep(R, L, r)))
    move = v * np.where(r > 1e-5, r2 / np.maximum(r, 1e-5) - 1, 0)[:, None]
    # the teardrop's taper past the shaft along the slit, across it (as ring's zip)
    pa = A[:, 3] - a0
    x = np.abs(pa)
    D = np.where(pa >= 0, np.maximum(H[:, 0] - a0, Rc + 0.25), np.maximum(H[:, 1] + a0, Rc + 0.25))
    xt = Rc * Rc / D
    ht = Rc * np.sqrt(np.maximum(1 - Rc * Rc / (D * D), 0))
    hz = np.where(x > xt, ht * np.clip((D - x) / np.maximum(D - xt, 1e-3), 0, 1), 0.0)
    bb = np.abs(B[:, 3])
    have = np.maximum(np.abs(np.einsum("ni,ni->n", move, sb)) * (np.sign(np.einsum("ni,ni->n", move, sb)) == np.sign(B[:, 3])), 0)
    Lo = np.maximum(3.0, 2.5 * hz)
    extra = np.maximum(hz * (1 - np.minimum(bb / Lo, 1)) - have, 0) * _smoothstep(0.0, 0.35, bb) * _smoothstep(Rc, Rc + 1.0, x)
    move = move + sb * (np.sign(B[:, 3]) * extra)[:, None]
    return rest_w + move * np.clip(gate, 0, 1)[:, None]


def ring_only(shape, frame, rest_w, body=None):
    return ring(shape, frame, rest_w, body, zip_=False)


def ring_over_game(shape, frame, rest_w, body=None, power=1.0):
    """the game's result, handed over to the ring where the ring applies (its gate x weight): what turning the older layers
    (the cage's own opening, the hug, the smoothing) off round the shaft would give, the jiggle kept elsewhere"""
    g_now = game(shape, frame, rest_w)
    if shape.opening is None:
        return g_now
    *_, gate = _section(shape, frame, rest_w)
    w = np.clip(gate, 0, 1) ** power
    return g_now + (ring(shape, frame, rest_w) - g_now) * w[:, None]


def ring_over_game_wide(shape, frame, rest_w, body=None):
    return ring_over_game(shape, frame, rest_w, body, power=0.35)


METHODS = {"game": game, "rest": rest, "teardrop": teardrop, "ring": ring, "ring3d": ring3d, "ring_only": ring_only, "ring_over_game": ring_over_game,
           "ring_over_game_wide": ring_over_game_wide}


def _roll(p: np.ndarray, frame: Frame, kappa: float = 1.0, out: float = 0.05):
    """the radial ring about the shaft's axis, with the skin the shaft passes through rolled in: inside its radius at rest,
    the nearer the axis the deeper along the shaft (by kappa x what it lacked of the radius) and just outside it, so a
    sheet the shaft pierces becomes a sleeve in order (nearest the axis deepest) instead of crushed flat onto it"""
    q, ax, R, _ = _axis_nearest(p, frame)
    v = p - q
    v -= ax * np.einsum("ni,ni->n", v, ax)[:, None]
    r = np.linalg.norm(v, axis=1)
    L = np.maximum(3.0, 2.5 * R)
    r2 = np.sqrt(r * r + R * R * (1 - _smoothstep(R, L, r)))
    r2 = np.where(r < R, np.maximum(r2, R + out * (1 - r / np.maximum(R, 1e-5))), r2)
    radial = v * np.where(r > 1e-5, r2 / np.maximum(r, 1e-5) - 1, 0)[:, None]
    deep = ax * (kappa * np.maximum(R - r, 0))[:, None]
    return radial + deep


def roll(shape: Shape, frame: Frame, rest_w: np.ndarray, body: Shape | None = None, kappa: float = 1.0) -> np.ndarray:
    if shape.opening is None:
        return rest_w
    *_, gate = _section(shape, frame, rest_w)
    return rest_w + _roll(rest_w, frame, kappa) * np.clip(gate, 0, 1)[:, None]


METHODS.update({"roll": roll, "roll_half": lambda s, f, r, b=None: roll(s, f, r, b, 0.5), "roll_back": lambda s, f, r, b=None: roll(s, f, r, b, -1.0)})


def _ring_sided(shape, frame, rest_w, body=None, c=0.5, gate_pow=0.35, soft=0.0):
    """the ring with each vertex kept on its own side of the slit (its rest B.w): near the shaft's axis the push's direction
    leans toward that side by c x R, so two neighbours either side of a centre that misses the slit's line no longer get
    flung to opposite sides of the shaft (a fold on its surface)"""
    g_now = game(shape, frame, rest_w)
    if shape.opening is None:
        return g_now
    A, B, H, sa, sb, a0, b0, R, gate = _section(shape, frame, rest_w)
    pa, pb = A[:, 3] - a0, B[:, 3] - b0
    s = np.clip(B[:, 3] / soft, -1, 1) if soft > 0 else np.where(B[:, 3] >= 0, 1.0, -1.0)
    L = np.maximum(3.0, 2.5 * R)
    r = np.hypot(pa, pb)
    near = 1 - _smoothstep(0.0, R, r)
    qb = pb + s * c * R * near  # the push's direction, leaned to the vertex's side
    q = np.maximum(np.hypot(pa, qb), 1e-5)
    r2 = np.sqrt(r * r + R * R * (1 - _smoothstep(R, L, r)))
    da, db = pa / q * r2 - pa, qb / q * r2 - pb
    ring_p = rest_w + (sa * da[:, None] + sb * db[:, None]) * gate[:, None]
    w = np.clip(gate, 0, 1) ** gate_pow
    return g_now + (ring_p - g_now) * w[:, None]


METHODS.update({f"sided{c}": (lambda s, f, r, b=None, c=c: _ring_sided(s, f, r, b, c)) for c in (0.0, 0.3, 0.6, 1.0)})
METHODS.update({"sided0.6p1": lambda s, f, r, b=None: _ring_sided(s, f, r, b, 0.6, 1.0)})
METHODS.update({f"soft{c}_{k}": (lambda s, f, r, b=None, c=c, k=k: _ring_sided(s, f, r, b, c, 0.35, k)) for c in (0.6, 1.0) for k in (0.05, 0.15, 0.3)})


def _wrap(shape, frame, rest_w, body=None, gate_pow=0.35, mix=1.0):
    """the slit's walls wrapped round the shaft, each round its own side: a point at pa along the slit (from the shaft's middle)
    goes out across to the circle's edge there, s * sqrt(R^2 - pa^2), on its rest side s, fading over L off the wall. Nothing moves
    along the slit, so the walls no longer bunch at the shaft's top and bottom (two flat sheets in game); mix blends with the ring"""
    g_now = game(shape, frame, rest_w)
    if shape.opening is None:
        return g_now
    A, B, H, sa, sb, a0, b0, R, gate = _section(shape, frame, rest_w)
    pa, pb = A[:, 3] - a0, B[:, 3] - b0
    s = np.where(B[:, 3] >= 0, 1.0, -1.0)
    L = np.maximum(3.0, 2.5 * R)
    half = np.sqrt(np.maximum(R * R - pa * pa, 0))
    # the lips past the shaft along the slit: the teardrop's taper toward each end, so the circle's top and bottom close smoothly
    D = np.where(pa >= 0, np.maximum(H[:, 0] - a0, R + 0.25), np.maximum(H[:, 1] + a0, R + 0.25))
    x = np.abs(pa)
    xt = R * R / D
    ht = R * np.sqrt(np.maximum(1 - R * R / (D * D), 0))
    taper = np.where(x > xt, ht * np.clip((D - x) / np.maximum(D - xt, 1e-3), 0, 1), half)
    want = np.where(x <= xt, half, taper)
    out = np.maximum(want - s * pb, 0)  # how far short of the circle's edge (or taper) the vertex is, on its side
    db = s * out * (1 - _smoothstep(0, L, np.abs(pb)))
    wrap_p = rest_w + sb * (db * gate)[:, None]
    if mix < 1:
        wrap_p = mix * wrap_p + (1 - mix) * _ring_sided(shape, frame, rest_w, body, 0.6, 1.0)
    w = np.clip(gate, 0, 1) ** gate_pow
    return g_now + (wrap_p - g_now) * w[:, None]


METHODS.update({"wrap": _wrap, "wrap_half": lambda s, f, r, b=None: _wrap(s, f, r, b, mix=0.5)})


def _poles(shape, frame, rest_w, body=None, w0=0.25, c=0.6):
    """the sided ring, then the slit's own line (|B.w| under w0, where triangles bridge the two sides) slid along the slit to the
    shaft's top or bottom (whichever its rest pa is nearer): a triangle bridging the slit inside the shaft's footprint had one
    corner on each side of the shaft, a flat sheet across the hole; with its slit corners at the pole it becomes a sliver there"""
    p = _ring_sided(shape, frame, rest_w, body, c, 0.35)
    if shape.opening is None:
        return p
    A, B, H, sa, sb, a0, b0, R, gate = _section(shape, frame, rest_w)
    pa, pb = A[:, 3] - a0, B[:, 3] - b0
    cr = rest_w - sa * A[:, 3:4] - sb * B[:, 3:4]
    q = p - cr
    x = np.einsum("ni,ni->n", q, sa) - a0
    y = np.einsum("ni,ni->n", q, sb) - b0
    k = (1 - _smoothstep(0.5 * w0, w0, np.abs(B[:, 3]))) * (1 - _smoothstep(R, R + 1.0, np.abs(pa))) * np.clip(gate, 0, 1)
    tx = np.where(pa >= 0, 1.0, -1.0) * np.maximum(np.abs(x), R)
    return p + (sa * ((tx - x) * k)[:, None] + sb * ((0 - y) * k)[:, None])


METHODS.update({f"poles{w}": (lambda s, f, r, b=None, w=w: _poles(s, f, r, b, w)) for w in (0.15, 0.25, 0.4)})
METHODS.update({f"wrapmix{m}": (lambda s, f, r, b=None, m=m: _wrap(s, f, r, b, mix=m)) for m in (0.25, 0.5, 0.75)})
METHODS.update({f"sided{c}": (lambda s, f, r, b=None, c=c: _ring_sided(s, f, r, b, c)) for c in (0.8, 1.2, 1.6)})


def _wrap2(shape, frame, rest_w, body=None, mix=0.5, c=0.6, Lk=1.75):
    """_wrap with the push across the slit kept in order: a vertex u = s*pb off the slit's line goes to sqrt(u^2 + W^2 (1 - f)),
    W the circle's (or taper's) half width at its pa, f easing 0 -> 1 from W to Lk*W: one to one across the wall, so its layers
    can't pass each other (the plain wrap put a vertex further off the line nearer it than its inner neighbour: folds)"""
    g_now = game(shape, frame, rest_w)
    if shape.opening is None:
        return g_now
    A, B, H, sa, sb, a0, b0, R, gate = _section(shape, frame, rest_w)
    pa, pb = A[:, 3] - a0, B[:, 3] - b0
    s = np.where(B[:, 3] >= 0, 1.0, -1.0)
    D = np.where(pa >= 0, np.maximum(H[:, 0] - a0, R + 0.25), np.maximum(H[:, 1] + a0, R + 0.25))
    x = np.abs(pa)
    xt = R * R / D
    ht = R * np.sqrt(np.maximum(1 - R * R / (D * D), 0))
    W = np.where(x <= xt, np.sqrt(np.maximum(R * R - pa * pa, 0)), ht * np.clip((D - x) / np.maximum(D - xt, 1e-3), 0, 1))
    u = s * pb
    uu = np.maximum(u, 0)
    Lw = np.maximum(Lk * W, W + 1e-3)
    to = np.sqrt(uu * uu + W * W * (1 - _smoothstep(W, Lw, uu)))
    db = s * (to - uu)  # a vertex past the line on the other side (u < 0) moves as if on it
    wrap_p = rest_w + sb * (db * gate)[:, None]
    if mix < 1:
        wrap_p = mix * wrap_p + (1 - mix) * _ring_sided(shape, frame, rest_w, body, c, 1.0)
    w = np.clip(gate, 0, 1) ** 0.35
    return g_now + (wrap_p - g_now) * w[:, None]


METHODS.update({f"w2_{m}_{k}": (lambda s, f, r, b=None, m=m, k=k: _wrap2(s, f, r, b, mix=m, Lk=k)) for m in (0.5, 0.75, 1.0) for k in (1.75, 2.5, 4.0)})


def _wrap3(shape, frame, rest_w, body=None, mix=0.5, c=0.6, Lk=2.5, follow=1.0):
    """_wrap2 measured from the slit's own line (u = |B.w|, never negative, so nothing is clamped flat), the circle's middle moved
    onto the shaft (b0, the shaft's offset across the slit) near the line and easing back to the rest further out"""
    g_now = game(shape, frame, rest_w)
    if shape.opening is None:
        return g_now
    A, B, H, sa, sb, a0, b0, R, gate = _section(shape, frame, rest_w)
    pa = A[:, 3] - a0
    s = np.where(B[:, 3] >= 0, 1.0, -1.0)
    D = np.where(pa >= 0, np.maximum(H[:, 0] - a0, R + 0.25), np.maximum(H[:, 1] + a0, R + 0.25))
    x = np.abs(pa)
    xt = R * R / D
    ht = R * np.sqrt(np.maximum(1 - R * R / (D * D), 0))
    W = np.where(x <= xt, np.sqrt(np.maximum(R * R - pa * pa, 0)), ht * np.clip((D - x) / np.maximum(D - xt, 1e-3), 0, 1))
    u = np.abs(B[:, 3])
    Lw = np.maximum(Lk * W, W + 1e-3)
    fade = 1 - _smoothstep(W, Lw, u)
    to = np.sqrt(u * u + W * W * fade)
    db = s * (to - u) + follow * b0 * fade * (W > 0)
    wrap_p = rest_w + sb * (db * gate)[:, None]
    if mix < 1:
        wrap_p = mix * wrap_p + (1 - mix) * _ring_sided(shape, frame, rest_w, body, c, 1.0)
    w = np.clip(gate, 0, 1) ** 0.35
    return g_now + (wrap_p - g_now) * w[:, None]


METHODS.update({f"w3_{m}_{fo}": (lambda s, f, r, b=None, m=m, fo=fo: _wrap3(s, f, r, b, mix=m, follow=fo)) for m in (0.5, 0.75, 1.0) for fo in (0.0, 1.0)})


def _oval(shape, frame, rest_w, body=None, mix=1.0, Lk=2.5, c=0.6):
    """the canal's cross-section, a flat oval, mapped onto the shaft's circle without cutting: along the slit stretched so its ends
    (roof and floor, H.x / H.y from the shaft's middle) reach the circle's top and bottom when they fall short of R, then each wall
    wrapped round its own side at that place (as _wrap2). The roof and floor go over the shaft instead of spanning it flat"""
    g_now = game(shape, frame, rest_w)
    if shape.opening is None:
        return g_now
    A, B, H, sa, sb, a0, b0, R, gate = _section(shape, frame, rest_w)
    pa, pb = A[:, 3] - a0, B[:, 3] - b0
    s = np.where(B[:, 3] >= 0, 1.0, -1.0)
    Dr = np.where(pa >= 0, H[:, 0] - a0, H[:, 1] + a0)
    st = np.where(Dr < R, R / np.maximum(Dr, 0.05), 1.0)
    # the stretch fades out past the slit's end so the skin beyond follows smoothly
    over = np.abs(pa) - np.maximum(Dr, 0)
    st = 1 + (st - 1) * (1 - _smoothstep(0, R, over))
    pa2 = pa * st
    D = np.maximum(Dr * st, R + 0.25)
    x = np.abs(pa2)
    xt = R * R / D
    ht = R * np.sqrt(np.maximum(1 - R * R / (D * D), 0))
    W = np.where(x <= xt, np.sqrt(np.maximum(R * R - pa2 * pa2, 0)), ht * np.clip((D - x) / np.maximum(D - xt, 1e-3), 0, 1))
    uu = np.maximum(s * pb, 0)
    Lw = np.maximum(Lk * W, W + 1e-3)
    to = np.sqrt(uu * uu + W * W * (1 - _smoothstep(W, Lw, uu)))
    fade = 1 - _smoothstep(W, Lw, uu)
    da = (pa2 - pa) * np.where(W > 0, 1.0, 0.0) * np.maximum(fade, 1 - _smoothstep(0, Lk * R, uu))
    db = s * (to - uu)
    p = rest_w + (sa * (da * gate)[:, None] + sb * (db * gate)[:, None])
    if mix < 1:
        p = mix * p + (1 - mix) * _ring_sided(shape, frame, rest_w, body, c, 1.0)
    w = np.clip(gate, 0, 1) ** 0.35
    return g_now + (p - g_now) * w[:, None]


METHODS.update({"oval": _oval, "oval_half": lambda s, f, r, b=None: _oval(s, f, r, b, mix=0.5), "oval_75": lambda s, f, r, b=None: _oval(s, f, r, b, mix=0.75)})
