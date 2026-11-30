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


METHODS = {"game": game, "rest": rest, "teardrop": teardrop, "ring": ring, "ring_only": ring_only, "ring_over_game": ring_over_game,
           "ring_over_game_wide": ring_over_game_wide}
