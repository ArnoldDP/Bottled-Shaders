"""Reads a soft body capture (SoftBody.cpp, C:/OCM/capture/seq/<shape>/) into numpy arrays.

static.bin: u32 magic 'SPAC', count, stride, skinAt, then length-prefixed blocks: the rest vertex buffer (as drawn
before our deformation), the triangles (u16 x3), the opening coordinates (3 float4 per vertex, may be empty).
fNNNN.bin: f32 frame time, then blocks: the drawn vertex buffer, each vertex's skin rows (3 float4), the frame's
shader parameters (the cbuffer: see SoftBody.cpp kShader's cbuffer P).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def _blocks(buf: bytes, at: int):
    out = []
    while at + 4 <= len(buf):
        (n,) = struct.unpack_from("<I", buf, at)
        out.append(buf[at + 4 : at + 4 + n])
        at += 4 + n
    return out


def _positions(vb: bytes, count: int, stride: int) -> np.ndarray:
    a = np.frombuffer(vb, dtype=np.uint8)[: count * stride].reshape(count, stride)
    return a[:, :12].copy().view(np.float32).reshape(count, 3).astype(np.float64)


@dataclass
class Capsule:
    a: np.ndarray  # end point
    b: np.ndarray
    ra: float      # radius at each end (sign: an open end in the shader; magnitude kept here)
    rb: float


@dataclass
class Frame:
    dt: float
    drawn_local: np.ndarray   # (n, 3) as drawn, the shape's own space
    skin: np.ndarray          # (n, 3, 4) rows: world = skin @ [p, 1]
    shafts: list[list[Capsule]]  # each shaft a chain of capsules
    nc: tuple[int, int, int, int]

    def world(self, local: np.ndarray) -> np.ndarray:
        h = np.concatenate([local, np.ones((len(local), 1))], axis=1)
        return np.einsum("nij,nj->ni", self.skin[:, :, :4], h)

    def rot(self, v: np.ndarray) -> np.ndarray:
        """a skin-space direction per vertex, into the world"""
        return np.einsum("nij,nj->ni", self.skin[:, :, :3], v)


@dataclass
class Shape:
    name: str
    count: int
    stride: int
    rest_local: np.ndarray
    tris: np.ndarray            # (t, 3)
    opening: np.ndarray | None  # (n, 3, 4)
    frames: list[Frame] = field(default_factory=list)

    @property
    def weld(self) -> np.ndarray:
        """per vertex: the body vertex its open edge is welded to, -1 none"""
        if self.opening is None:
            return np.full(self.count, -1)
        bits = self.opening[:, 2, 3].astype(np.float32).view(np.uint32)
        idx = (bits & 0xFFFFF).astype(np.int64) - 1
        return np.where((bits & 0xFFFFF) > 0, idx, -1)


def _shafts(params: bytes) -> tuple[list[list[Capsule]], tuple[int, int, int, int]]:
    nc = struct.unpack_from("<4I", params, 32)
    ca = np.frombuffer(params, dtype=np.float32, count=96 * 4, offset=48).reshape(96, 4)
    cb = np.frombuffer(params, dtype=np.float32, count=96 * 4, offset=48 + 96 * 16).reshape(96, 4)
    tight = (nc[3] >> 13) & 127
    chains: list[list[Capsule]] = []
    k = tight
    while k < nc[0]:
        chain = [k]
        j = k + 1
        while j < nc[0] and np.linalg.norm(cb[j - 1, :3] - ca[j, :3]) < 1e-3:
            chain.append(j)
            j += 1
        chains.append([Capsule(ca[c, :3].astype(np.float64), cb[c, :3].astype(np.float64), abs(float(ca[c, 3])), abs(float(cb[c, 3]))) for c in chain])
        k = j
    return chains, nc


def load_shape(folder: Path) -> Shape:
    raw = (folder / "static.bin").read_bytes()
    magic, count, stride, _skin_at = struct.unpack_from("<4I", raw, 0)
    assert magic == 0x43415053, f"{folder}: not a capture"
    base, tris, opening = _blocks(raw, 16)
    t = np.frombuffer(tris, dtype=np.uint16).reshape(-1, 3).astype(np.int64)
    t = t[(t < count).all(axis=1)]
    # 3 float4 per vertex, then (a genital shape with a canal tube) 2 more per vertex: the tube's normal and depth past its seam, its length
    tube = np.frombuffer(opening[count * 48 : count * 80], dtype=np.float32).reshape(-1, 2, 4).astype(np.float64) if len(opening) >= count * 80 else None
    opening = opening[: count * 48]
    op = np.frombuffer(opening, dtype=np.float32).reshape(-1, 3, 4).astype(np.float64) if len(opening) >= count * 48 else None
    if op is not None:
        op = op[:count]
        # the weld index is integer bits in a float slot: keep its bits exact
        op_bits = np.frombuffer(opening, dtype=np.float32).reshape(-1, 3, 4)[:count, 2, 3]
        op[:, 2, 3] = op_bits.astype(np.float64)
    shape = Shape(folder.name, count, stride, _positions(base, count, stride), t, op)
    shape.tube = tube
    for f in sorted(folder.glob("f*.bin")):
        b = f.read_bytes()
        (dt,) = struct.unpack_from("<f", b, 0)
        drawn, skin, params = _blocks(b, 4)
        if len(skin) < count * 48 or len(params) < 48 + 96 * 32:
            continue
        sk = np.frombuffer(skin, dtype=np.float32)[: count * 12].reshape(count, 3, 4).astype(np.float64)
        shafts, nc = _shafts(params)
        # after the rows (newer captures): each vertex's swing from the bone springs, in the shape's space
        swing = np.frombuffer(skin, dtype=np.float32)[count * 12 : count * 16].reshape(count, 4)[:, :3].astype(np.float64) if len(skin) >= count * 64 else None
        fr = Frame(dt, _positions(drawn, count, stride), sk, shafts, nc)
        fr.swing = swing
        shape.frames.append(fr)
    return shape


def load_bones(folder: Path):
    """the palette's bones, when the capture has them: names, skin-to-bone (n, 13), and per frame world and local (f, n, 2, 13);
    13 = rotation rows (9), translation (3), scale"""
    st = folder / "bones.bin"
    if not st.exists():
        return None
    raw = st.read_bytes()
    (n,) = struct.unpack_from("<I", raw, 0)
    names, s2b = [], []
    for k in range(n):
        o = 4 + k * (64 + 52)
        names.append(raw[o : o + 64].split(b"\0")[0].decode("utf-8", "replace"))
        s2b.append(np.frombuffer(raw[o + 64 : o + 116], np.float32))
    frames = [np.frombuffer(f.read_bytes(), np.float32).reshape(n, 2, 13).astype(np.float64) for f in sorted(folder.glob("b[0-9]*.bin"))]
    return names, np.array(s2b, np.float64), np.array(frames)


def load(root: Path = Path("C:/OCM/capture/seq")) -> dict[str, Shape]:
    return {d.name: load_shape(d) for d in sorted(root.iterdir()) if (d / "static.bin").exists()}
