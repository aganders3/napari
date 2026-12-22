"""Shapes ray-traced through a grid of bricks (experimental).

All the shapes, in any plane (parallel or not), go into one uniform 3D grid
of bricks. Each brick lists the shapes that pass through it: whether the
projection of the brick center onto the shape's plane is inside (even-odd),
and the edges near the brick.

One box around the grid is drawn (its back faces: one fragment per pixel).
Each fragment walks the bricks along its view ray, front to back. In a
brick, each shape contributes where the ray hits its plane (fill), or passes
near an edge (stroke), if that point of the ray is in the brick. A
brick's contributions are composited in depth order. If strokes can hit
away from their planes, the hits are sorted before compositing. The walk
stops once the pixel is effectively opaque.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from vispy import gloo
from vispy.visuals import Visual
from vispy.visuals.filters import Alpha

from napari._vispy.visuals._shapes_bricks_shader import (
    FRAGMENT_SHADER,
    SHAPE_TEXELS,
    VERTEX_SHADER,
)

_TEX_WIDTH = 4096
_BRICKS = 32  # along the longest side
_PAD = 0.05  # room around the shapes for edits (of their size)
_EDGES = 8  # (stacks) edges per brick, in each plane
_MAX_BRICKS = 1 << 21
_THREADS = min(8, os.cpu_count() or 1)  # building the bricks
_PER_THREAD = 25000  # points, at least, per thread of building
# texels of data (indices are float32: exact up to 2**24)
_MAX_TEXELS = (1 << 24) - _TEX_WIDTH
# stacks of planes: planes per brick along the stack; the shapes of one
# plane (a brick of one plane, or a slab thinner than the planes' spacing)
# composited in their order, front to back, without sorting
_STACK_PLANES = 2
# stacks: the bricks of an edge reach less far along the stack axis (this
# much of the margin, beyond the half width), so that a brick seldom lists
# the shapes of the planes of its neighbours
_STACK_MARGIN = 0.25


def _box_template():
    """(corner, top) of the vertices of the outward-facing triangles of a box.

    Corners 0..3 are counter-clockwise: (1, 1), (0, 1), (0, 0), (1, 0).
    """
    tris = []
    for k in range(1, 3):
        tris += [(0, 1), (k, 1), (k + 1, 1)]  # top (+z)
        tris += [(0, 0), (k + 1, 0), (k, 0)]  # bottom (-z)
    for k in range(4):
        k1 = (k + 1) % 4
        tris += [(k, 0), (k1, 0), (k1, 1), (k, 0), (k1, 1), (k, 1)]
    return np.array(tris, dtype=np.float32)


def _radix_argsort(keys, n_bits):
    """Stable argsort of non-negative integers (16 bit radix passes)."""
    keys = np.asarray(keys)
    order = np.argsort((keys & 0xFFFF).astype(np.uint16), kind='stable')
    for shift in range(16, max(n_bits, 1), 16):
        digit = ((keys[order] >> shift) & 0xFFFF).astype(np.uint16)
        order = order[np.argsort(digit, kind='stable')]
    return order


def flatten(paths):
    """Vertices (float64) and number of vertices of each path."""
    lengths = np.array([len(p) for p in paths], dtype=np.int64)
    if not len(paths):
        return np.zeros((0, 2)), lengths
    return np.concatenate(paths).astype(np.float64, copy=False), lengths


def edge_kinds(verts, lengths, closed):
    """Kind of the edge from each vertex to the next one of its shape.

    0: no edge, 1: fill only, 2: fill and stroke. Edges that appear twice
    in a shape (the bridges to holes) are not stroked: with an even number
    of them, all are 1 (and are left out of the cells: they cross any
    segment an even number of times), with an odd number, all but one.
    """
    n_v = len(verts)
    lengths = np.asarray(lengths, np.int64)
    first = np.cumsum(lengths) - lengths
    sid = np.repeat(np.arange(len(lengths)), lengths)
    closed = np.asarray(closed, bool)
    nz = lengths > 0
    nxt = np.arange(1, n_v + 1)
    last = first + lengths - 1
    nxt[last[nz]] = first[nz]
    valid = np.ones(n_v, bool)
    valid[last[nz & ~closed]] = False
    a_all, b_all = verts, verts[nxt] if n_v else verts
    valid &= np.any(a_all != b_all, axis=1)
    kind = 2.0 * valid
    # Duplicate edges (either direction, same shape): hash the edges, then
    # compare exactly only those whose hashes collide.
    cand = np.flatnonzero(valid & (lengths[sid] > 2))
    if len(cand):
        ab = np.ascontiguousarray(np.hstack([a_all[cand], b_all[cand]])).view(
            np.uint64
        )
        mix = np.array(
            [0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F], dtype=np.uint64
        )
        with np.errstate(over='ignore'):
            ha = ab[:, 0] * mix[0] ^ ab[:, 1] * mix[1]
            hb = ab[:, 2] * mix[0] ^ ab[:, 3] * mix[1]
            # symmetric in a, b
            h = (ha + hb) ^ (ha * hb) ^ sid[cand].astype(np.uint64) * mix[1]
        h >>= np.uint64(16)  # 48 bits: 3 radix passes
        order = _radix_argsort(h, 48)
        hs = h[order]
        same = hs[1:] == hs[:-1]
        dup = np.zeros(len(cand), bool)
        dup[1:] |= same
        dup[:-1] |= same
        maybe = cand[order[dup]]
        if len(maybe):
            a_m, b_m = a_all[maybe], b_all[maybe]
            swap = (a_m[:, 0] > b_m[:, 0]) | (
                (a_m[:, 0] == b_m[:, 0]) & (a_m[:, 1] > b_m[:, 1])
            )
            ends = np.where(
                swap[:, None], np.hstack([b_m, a_m]), np.hstack([a_m, b_m])
            )
            keys = np.column_stack([sid[maybe], ends])
            _, first, inv, counts = np.unique(
                keys,
                axis=0,
                return_index=True,
                return_inverse=True,
                return_counts=True,
            )
            kind[maybe[counts[inv.ravel()] > 1]] = 1.0
            odd = (counts > 1) & (counts % 2 == 1)
            kind[maybe[first[odd]]] = 2.0
    return kind


def _matrix(transform):
    """4x4 (column vectors) of a linear (projective) vispy transform."""
    return np.asarray(transform.map(np.eye(4)), np.float64).T


def _project(matrix, pts):
    """(N, 3) points through a 4x4 (homogeneous) matrix."""
    q = np.asarray(pts, np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    w = np.asarray(pts, np.float64) @ matrix[3, :3] + matrix[3, 3]
    return q / w[:, None]


def _rows(a):
    """(n, 4) texels -> rows of at most _TEX_WIDTH (zero padded)."""
    w = min(len(a), _TEX_WIDTH) or 1
    h = -(-len(a) // w) or 1
    out = np.zeros((h * w, 4), np.float32)
    out[: len(a)] = a
    return out.reshape(h, w, 4)


def _expand3(lo, hi):
    """All the integer points of the boxes lo..hi (inclusive): (item, ijk)."""
    dims = np.maximum(hi - lo + 1, 0)
    cnt = dims.prod(1)
    item = np.repeat(np.arange(len(lo)), cnt)
    local = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    dx, dy = dims[item, 0], dims[item, 1]
    ijk = np.column_stack([local % dx, (local // dx) % dy, local // (dx * dy)])
    return item, lo[item] + ijk


def _edge_bricks(a, b, grow, g0, size, lo, hi, s):
    """The bricks (within lo..hi) whose box, grown by grow (per segment and
    axis), meets segment a -> b: (segment, ijk).

    For each row of bricks along axis s (each brick across it, of the
    segment's bounding box), the run of bricks along s that the part of the
    segment in the (grown) row spans."""
    p, q = [i for i in range(3) if i != s]
    blo = np.floor((np.minimum(a, b) - grow - g0) / size).astype(np.int64)
    bhi = np.floor((np.maximum(a, b) + grow - g0) / size).astype(np.int64)
    blo, bhi = np.maximum(blo, lo), np.minimum(bhi, hi)
    dims = np.maximum(bhi - blo + 1, 0)
    cnt = dims[:, p] * dims[:, q]
    item = np.repeat(np.arange(len(a)), cnt)
    local = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    row = {p: blo[item, p] + local % dims[item, p]}
    row[q] = blo[item, q] + local // dims[item, p]
    # (the part of the segment in the row: t0..t1)
    t0 = np.zeros(len(item))
    t1 = np.ones(len(item))
    for ax in (p, q):
        g = grow[item, ax]
        w0 = g0[ax] + row[ax] * size[ax] - g
        w1 = w0 + size[ax] + 2 * g
        av = a[item, ax]
        dv = b[item, ax] - av
        flat = dv == 0
        with np.errstate(divide='ignore', invalid='ignore'):
            ta, tb = (w0 - av) / dv, (w1 - av) / dv
        off = flat & ((av < w0) | (av > w1))
        t0 = np.maximum(t0, np.where(flat, -np.inf, np.minimum(ta, tb)))
        t1 = np.minimum(t1, np.where(flat, np.inf, np.maximum(ta, tb)))
        t1[off] = -np.inf
    keep = t0 <= t1
    item, t0, t1 = item[keep], t0[keep], t1[keep]
    row = {ax: v[keep] for ax, v in row.items()}
    xa = a[item, s] + t0 * (b[item, s] - a[item, s])
    xb = a[item, s] + t1 * (b[item, s] - a[item, s])
    g = grow[item, s]
    i0 = np.floor((np.minimum(xa, xb) - g - g0[s]) / size[s]).astype(np.int64)
    i1 = np.floor((np.maximum(xa, xb) + g - g0[s]) / size[s]).astype(np.int64)
    i0 = np.maximum(i0, blo[item, s])
    i1 = np.minimum(i1, bhi[item, s])
    run = np.maximum(i1 - i0 + 1, 0)
    r = np.repeat(np.arange(len(item)), run)
    ijk = np.empty((len(r), 3), np.int64)
    ijk[:, s] = (
        i0[r] + np.arange(len(r)) - np.repeat(np.cumsum(run) - run, run)
    )
    ijk[:, p] = row[p][r]
    ijk[:, q] = row[q][r]
    return item[r], ijk


def _seg_dist3(c, a, b):
    e = b - a
    ee = np.maximum((e * e).sum(1), 1e-30)
    t = np.clip(((c - a) * e).sum(1) / ee, 0, 1)
    return np.linalg.norm(c - a - t[:, None] * e, axis=1)


def _seg_dist0(segs):
    """Distance from the origin to each segment (ax, ay, bx, by)."""
    a = segs[:, :2].astype(np.float64)
    e = segs[:, 2:] - a
    ee = np.maximum((e * e).sum(1), 1e-30)
    t = np.clip(-(a * e).sum(1) / ee, 0, 1)
    return np.linalg.norm(a + t[:, None] * e, axis=1)


def make_grid(
    v3,
    hw,
    margin_frac=0.125,
    n_long=_BRICKS,
    stack=None,
    n_edges=0,
    coarsen=1.0,
):
    """Bricks (size b (x, y, z), from g0, n along x, y, z) around points v3,
    with room for edits (_PAD).

    stack: (axis, offsets) of shapes in planes normal to an axis: bricks one
    plane spacing thick along it (at most as thick as wide), the planes in
    their middle (a 2D view along the axis then meets one plane per brick),
    and across it, narrower bricks for more edges per plane (about _EDGES
    per brick). coarsen: wider bricks (across a stack, else all).
    """
    lo3, hi3 = v3.min(0), v3.max(0)
    size = float((hi3 - lo3).max()) or 1.0
    pad = _PAD * size
    b0 = size / n_long
    b = np.full(3, b0 * (1.0 if stack is not None else coarsen))
    # (at least the widest stroke: see the ownership of strokes in the fragment shader)
    margin = max(margin_frac * b0, 2.0 * float(np.max(hw, initial=0.0)))
    rmax = float(np.max(hw, initial=0.0)) + margin
    g0 = lo3 - pad - rmax - 1e-6 * size
    flat = None
    planes = None  # (the offsets of the planes of a stack, sorted)
    if stack is not None:
        k, offsets = stack
        u = np.unique(np.round(np.asarray(offsets, np.float64), 9))
        planes = u
        if len(u) > 1:
            s = float(np.clip(np.diff(u).min(), b0 / 8, b0))
            # (_STACK_PLANES planes per brick, the boundaries between them)
            b[k] = max(min(_STACK_PLANES * s, b0), s)
            m = np.ceil((u[0] - 0.5 * s - g0[k]) / b[k])
            g0[k] = u[0] - 0.5 * s - m * b[k]
        o2 = [i for i in range(3) if i != k]
        area = float(np.prod(np.maximum(hi3[o2] - lo3[o2], 1e-3 * size)))
        per_plane = max(n_edges / len(u), 1.0)
        b[o2] = coarsen * float(
            np.clip(np.sqrt(area * _EDGES / per_plane), b0 / 16, b0)
        )
        if len(u) == 1:
            # one plane (e.g. a 2D layer): one brick deep, the plane in its
            # middle, thick enough for the strokes of incremental edits (see
            # _try_incremental: half widths up to half the margin)
            flat = k
            b[k] = max(float(b[o2].min()), 3.0 * margin * (1 + 1e-6))
            g0[k] = u[0] - 0.5 * b[k]

    def count(b):
        n = np.maximum(
            np.ceil((hi3 + pad + rmax + 1e-6 * size - g0) / b), 1
        ).astype(np.int64)
        if flat is not None:
            n[flat] = 1
        return n

    n = count(b)
    while np.prod(n) > _MAX_BRICKS:
        b = b * 1.25
        if flat is not None:
            g0[flat] = u[0] - 0.5 * b[flat]
        n = count(b)
    return {
        'g0': g0,
        'b': b,
        'n': n,
        'margin': margin,
        'kmargin': _STACK_MARGIN * margin,
        'stack': None if stack is None else stack[0],
        'planes': planes,
    }


def _stack(sh):
    """(axis, plane offsets) if all the shapes are in planes normal to one
    axis, else None."""
    nrm = np.cross(sh['ux'], sh['uy'])
    k = int(np.argmax(np.abs(nrm[0])))
    if not np.allclose(np.abs(nrm[:, k]), 1.0, atol=1e-9):
        return None
    return k, sh['o'][:, k]


def _inside(p, ps, a, b, es, closed):
    """Whether each point p (in the plane of shape ps) is inside its shape
    (even-odd: edges a -> b of shape es, sorted by shape; only closed shapes).

    A horizontal ray from a point to +x crosses an edge only if the point
    is level with it: each edge is tested against those points only (the
    points sorted by shape, then y). The test itself is exact (the same as
    in the fragment shader)."""
    inside = np.zeros(len(p), bool)
    sel = np.flatnonzero(closed[ps])
    if not len(sel) or not len(a):
        return inside
    # (sort keys: shape + y scaled to [0, 1), widened for rounding; the
    # candidates are then tested exactly)
    y0 = min(p[sel, 1].min(), a[:, 1].min(), b[:, 1].min())
    span = max(p[sel, 1].max(), a[:, 1].max(), b[:, 1].max()) - y0 or 1.0
    scale = 0.5 / span
    pkey = 2.0 * ps[sel] + (p[sel, 1] - y0) * scale
    order = np.argsort(pkey, kind='stable')
    pkey, sel = pkey[order], sel[order]
    ylo = np.minimum(a[:, 1], b[:, 1])
    yhi = np.maximum(a[:, 1], b[:, 1])
    eps = 1e-9
    i0 = np.searchsorted(pkey, 2.0 * es + (ylo - y0) * scale - eps)
    i1 = np.searchsorted(pkey, 2.0 * es + (yhi - y0) * scale + eps, 'right')
    cnt = np.maximum(i1 - i0, 0)
    if not cnt.sum():
        return inside
    edge = np.repeat(np.arange(len(a)), cnt)
    pt = sel[
        i0[edge] + np.arange(len(edge)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ]
    ay, by_ = a[edge, 1], b[edge, 1]
    px, py = p[pt, 0], p[pt, 1]
    cross = (ay > py) != (by_ > py)
    with np.errstate(divide='ignore', invalid='ignore'):
        x = a[edge, 0] + (py - ay) * (b[edge, 0] - a[edge, 0]) / (by_ - ay)
    hit = cross & (x > px) & (ps[pt] == es[edge])
    inside[:] = np.bincount(pt[hit], minlength=len(p)) & 1
    return inside


def build_bricks(shapes, grid, rect=None):
    """The lists of the bricks of rect.

    shapes: dict of per-shape arrays (draw order, bottom first): o, ux, uy
    (n, 3): origin and axes of the plane; paths (list of (m, 2), in the
    plane); closed, hw; ids: the index of each (increasing; default:
    0..n-1). grid: see
    make_grid; rect: (lo, hi) bricks (inclusive, (3,) each; None: all).
    The shapes must include all those within reach of rect.
    """
    o, ux, uy = shapes['o'], shapes['ux'], shapes['uy']
    nrm = np.cross(ux, uy)
    closed, hw = shapes['closed'], shapes['hw']
    verts, lengths = flatten(shapes['paths'])
    n_s = len(lengths)
    ids = shapes.get('ids')
    ids = np.arange(n_s) if ids is None else np.asarray(ids, np.int64)
    g0, b, n, margin = grid['g0'], grid['b'], grid['n'], grid['margin']
    rlo, rhi = (np.zeros(3, np.int64), n - 1) if rect is None else rect
    reach = hw + margin
    empty = {
        'segs': np.zeros((0, 4), np.float32),
        'ent': tuple(np.zeros(0, t) for t in (int, int, bool, int, int))
        + (np.zeros((0, 3)),),
    }
    if not len(verts):
        return empty
    kind = edge_kinds(verts, lengths, closed)
    sid = np.repeat(np.arange(n_s), lengths)
    first = np.cumsum(lengths) - lengths
    nxt = np.arange(1, len(verts) + 1)
    nxt[first + lengths - 1] = first
    v3 = o[sid] + verts[:, :1] * ux[sid] + verts[:, 1:] * uy[sid]

    # --- edges (stroked; fill-only bridge pairs cancel) -> bricks nearby:
    # within reach of the brick, exactly along its thinnest axis, and
    # across it, from its center less half its diagonal there
    e = np.flatnonzero(kind > 1.5)
    a3, b3 = v3[e], v3[nxt[e]]
    k = int(np.argmin(b))
    o2 = [i for i in range(3) if i != k]
    # (candidates: the bricks whose box, grown by that, meets the edge)
    grow = np.repeat(reach[sid[e]][:, None], 3, axis=1)
    grow[:, o2] += 0.5 * float(np.linalg.norm(b[o2]))
    # (a stack: along it, less far)
    ks = grid.get('stack')
    if ks is not None:
        reach_s = (hw + grid['kmargin'])[sid[e]]
        grow[:, ks] = np.minimum(grow[:, ks], reach_s)
    grow += 1e-7 * float(np.max(n * b))
    item, ijk = _edge_bricks(a3, b3, grow, g0, b, rlo, rhi, o2[0])
    cen = g0 + (ijk + 0.5) * b
    ai, bi = a3[item], b3[item]
    dk = np.maximum(
        np.maximum(
            np.minimum(ai[:, k], bi[:, k]) - (cen[:, k] + 0.5 * b[k]),
            (cen[:, k] - 0.5 * b[k]) - np.maximum(ai[:, k], bi[:, k]),
        ),
        0.0,
    )
    dx = np.maximum(
        _seg_dist3(cen[:, o2], ai[:, o2], bi[:, o2])
        - 0.5 * float(np.linalg.norm(b[o2])),
        0.0,
    )
    ok = dk**2 + dx**2 <= reach[sid[e]][item] ** 2
    if ks is not None:
        # (the planes of a stack are along its axis: the edge's, exactly)
        cen_s = cen[:, ks]
        ok &= np.abs(ai[:, ks] - cen_s) <= 0.5 * b[ks] + reach_s[item]
    item, ijk = item[ok], ijk[ok]
    brick_e = (ijk[:, 2] * n[1] + ijk[:, 1]) * n[0] + ijk[:, 0]
    pe = e[item]

    # --- closed shapes -> the bricks their plane crosses (inside refs)
    cl = np.flatnonzero(closed & (lengths > 2))
    slo, shi = _boxes(v3, lengths)
    qlo = np.maximum(np.floor((slo[cl] - g0) / b).astype(np.int64), rlo)
    qhi = np.minimum(np.floor((shi[cl] - g0) / b).astype(np.int64), rhi)
    item2, ijk2 = _expand3(qlo, qhi)
    k2 = cl[item2]
    cen2 = g0 + (ijk2 + 0.5) * b
    dpl = np.abs(((cen2 - o[k2]) * nrm[k2]).sum(1))
    ok = dpl <= 0.5 * (np.abs(nrm[k2]) * b).sum(1)
    k2, ijk2 = k2[ok], ijk2[ok]
    brick_s = (ijk2[:, 2] * n[1] + ijk2[:, 1]) * n[0] + ijk2[:, 0]

    # --- entries: (brick, shape), by brick, then by shape (the ids are
    # increasing: the same order), segments sorted with them
    key_e = brick_e * n_s + sid[pe]
    by_key = _radix_argsort(key_e, int(n.prod() * n_s).bit_length())
    pe, key_e = pe[by_key], key_e[by_key]
    run = np.flatnonzero(np.diff(key_e, prepend=-1) != 0)
    # (and the closed shapes' bricks without edges: merged in, the two
    # runs of sorted keys, then the duplicates dropped)
    key_s = brick_s * n_s + k2
    keys = np.concatenate([key_e[run], np.sort(key_s)])
    pos = np.concatenate([run, np.zeros(len(key_s), np.int64)])
    cnt = np.concatenate(
        [np.diff(np.append(run, len(key_e))), np.zeros(len(key_s), np.int64)]
    )
    order = np.argsort(keys, kind='stable')
    keys, pos, cnt = keys[order], pos[order], cnt[order]
    first_of_key = np.diff(keys, prepend=-1) != 0
    keys, pos, cnt = keys[first_of_key], pos[first_of_key], cnt[first_of_key]
    ent_brick, ent_local = keys // n_s, keys % n_s
    # the reference point: the brick center projected onto the plane
    ijk_e = np.column_stack(
        [
            ent_brick % n[0],
            (ent_brick // n[0]) % n[1],
            ent_brick // (n[0] * n[1]),
        ]
    )
    cen_e = g0 + (ijk_e + 0.5) * b
    rel = cen_e - o[ent_local]
    ref = np.column_stack(
        [(rel * ux[ent_local]).sum(1), (rel * uy[ent_local]).sum(1)]
    )
    fe = np.flatnonzero(kind > 0)
    inside = _inside(
        ref, ent_local, verts[fe], verts[nxt[fe]], sid[fe], closed
    )
    keep = inside | (cnt > 0)
    ent_brick, ent_local = ent_brick[keep], ent_local[keep]
    pos, cnt, ref, inside = pos[keep], cnt[keep], ref[keep], inside[keep]
    # (from the brick center: the reference point; from it: the segments,
    # so that all stays small, for precision)
    rel = rel[keep]
    nk = nrm[ent_local]
    ref3 = -(rel * nk).sum(1)[:, None] * nk
    seg_ent = np.repeat(np.arange(len(cnt)), cnt)
    first_seg = np.cumsum(cnt) - cnt
    src = pe[pos[seg_ent] + np.arange(len(seg_ent)) - first_seg[seg_ent]]
    r2 = ref[seg_ent]
    segs = np.hstack([verts[src] - r2, verts[nxt[src]] - r2]).astype(
        np.float32
    )
    # (nearest to the reference point first: see the early exit in the fragment shader;
    # one key, the entry + the distance scaled to [0, 1))
    dist = _seg_dist0(segs)
    key = seg_ent + dist / (1.0001 * dist.max(initial=0.0) + 1e-300)
    segs = segs[np.argsort(key, kind='stable')]
    return {
        'segs': segs,
        'ent': (ent_brick, ids[ent_local], inside, first_seg, cnt, ref3),
    }


def _boxes(v3, lengths):
    """(lo, hi) of the runs of points (lengths each; empty: inf, -inf)."""
    lo = np.full((len(lengths), 3), np.inf)
    hi = np.full((len(lengths), 3), -np.inf)
    ne = np.flatnonzero(lengths > 0)
    if len(ne):
        first = (np.cumsum(lengths) - lengths)[ne]
        lo[ne] = np.minimum.reduceat(v3, first, axis=0)
        hi[ne] = np.maximum.reduceat(v3, first, axis=0)
    return lo, hi


def _gather(planes):
    """Per-shape arrays of all the stacks (in order), and their sources."""
    cols = {k: [] for k in ('o', 'ux', 'uy', 'closed', 'hw', 'fill', 'edge')}
    paths, sources = [], []
    for _key, matrix, data in planes:
        m = np.asarray(matrix, np.float64)
        ps = data['paths']
        k = len(ps)
        z = data.get('z')
        z = np.zeros(k) if z is None else np.asarray(z, np.float64)
        org = (m @ np.column_stack([np.zeros((k, 2)), z, np.ones(k)]).T).T
        cols['o'].append(org[:, :3] / org[:, 3:])
        cols['ux'].append(np.tile(m[:3, 0], (k, 1)))
        cols['uy'].append(np.tile(m[:3, 1], (k, 1)))
        cols['closed'].append(np.asarray(data['closed'], bool).reshape(-1))
        cols['hw'].append(
            np.asarray(data['edge_width'], np.float64).reshape(-1) / 2
        )
        cols['fill'].append(
            np.asarray(data['fill_color'], np.float32).reshape(-1, 4)
        )
        cols['edge'].append(
            np.asarray(data['edge_color'], np.float32).reshape(-1, 4)
        )
        paths += [np.asarray(q, np.float64).reshape(-1, 2) for q in ps]
        src = data.get('sources')
        sources += list(src) if src is not None else [None] * k
    if not paths:
        return None
    sh = {k: np.concatenate(v) for k, v in cols.items()}
    sh['paths'] = paths
    sh['sources'] = sources
    return sh


def _moved(old, new, closed, tol):
    """The points of old and new paths on the edges that differ (a run of
    points edited, inserted or deleted), or None (most of the path)."""
    n0, n1 = len(old), len(new)
    m = min(n0, n1)
    if m < 3:
        return None
    diff = np.any(np.abs(old[:m] - new[:m]) > tol, axis=1)
    pre = int(np.argmax(diff)) if diff.any() else m
    diff = np.any(np.abs(old[n0 - m :][::-1] - new[n1 - m :][::-1]) > tol, 1)
    suf = int(np.argmax(diff)) if diff.any() else m
    suf = min(suf, m - pre)
    if n0 == n1 and pre == m:
        return np.zeros((0, 2))
    # (the points from the one before the run to the one after it)
    out = []
    for q, nq in ((old, n0), (new, n1)):
        i = np.arange(pre - 1, nq - suf + 1)
        if 2 * len(i) > nq:
            return None
        i = i % nq if closed else i[(i >= 0) & (i < nq)]
        out.append(q[i])
    return np.vstack(out)


def _balls(sh, ks, g0):
    """A bounding ball around each of shapes ks (including stroke):
    (center - g0, radius)."""
    verts, lengths = flatten([sh['paths'][k] for k in ks])
    out = np.zeros((len(ks), 4))
    out[:, 3] = -1.0
    ne = np.flatnonzero(lengths > 0)
    if len(ne):
        first = (np.cumsum(lengths) - lengths)[ne]
        mid = 0.5 * (
            np.minimum.reduceat(verts, first, axis=0)
            + np.maximum.reduceat(verts, first, axis=0)
        )
        d2 = ((verts - np.repeat(mid, lengths[ne], axis=0)) ** 2).sum(1)
        k = np.asarray(ks, np.int64)[ne]
        out[ne, :3] = (
            sh['o'][k]
            + mid[:, :1] * sh['ux'][k]
            + mid[:, 1:] * sh['uy'][k]
            - g0
        )
        out[ne, 3] = np.sqrt(np.maximum.reduceat(d2, first)) + sh['hw'][k]
    return out


def _outlines(sh):
    """Per shape: (vertex count, perimeter, in-plane width & height)."""
    verts, lengths = flatten(sh['paths'])
    per = np.zeros(len(lengths))
    wh = np.zeros((len(lengths), 2))
    ne = np.flatnonzero(lengths > 0)
    if len(ne):
        first = (np.cumsum(lengths) - lengths)[ne]
        nxt = np.arange(1, len(verts) + 1)
        nxt[first + lengths[ne] - 1] = first
        diff = verts[nxt] - verts
        edge = np.sqrt((diff * diff).sum(1))
        per[ne] = np.add.reduceat(edge, first)
        wh[ne] = np.maximum.reduceat(verts, first) - np.minimum.reduceat(
            verts, first
        )
    return lengths, per, wh


def _estimate_texels(sh, outlines, grid):
    """Closed-form estimate of brick list texels for sizing the grid once."""
    lengths, per, wh = outlines
    b, hw = grid['b'], sh['hw']
    reach = hw + grid['margin']
    k = grid['stack']
    if k is None:
        k = int(np.argmin(b))
    o2 = [i for i in range(3) if i != k]
    rho = reach + 0.5 * float(np.linalg.norm(b[o2]))
    box = (wh[:, 0] + 2 * rho) * (wh[:, 1] + 2 * rho)
    if grid['stack'] is not None:
        deep = 1.0 + 2.0 * np.minimum(hw + grid['kmargin'], reach) / b[k]
        unit = float(np.prod(b[o2])) / deep
        around = 2 * rho * per
        end = np.pi * rho**2
        inner = wh.prod(1)
    else:
        unit = float(np.prod(b))
        around = np.pi * rho**2 * per
        end = 4 / 3 * np.pi * rho**3
        thick = (np.abs(np.cross(sh['ux'], sh['uy'])) * b).sum(1)
        inner = wh.prod(1) * thick
        box = box * np.maximum(2 * rho, thick)
    segs = around + lengths * end
    ents = np.minimum(around + end + np.where(sh['closed'], inner, 0.0), box)
    return float(((segs + 2 * ents) / unit).sum())


def _aabb(sh, ks):
    """Bounding boxes (3D) of shapes ks (lo, hi: (n, 6)) and their points."""
    ks = np.asarray(ks, np.int64)
    verts, lengths = flatten([sh['paths'][k] for k in ks])
    sid = ks[np.repeat(np.arange(len(ks)), lengths)]
    o, ux, uy = sh['o'], sh['ux'], sh['uy']
    v3 = o[sid] + verts[:, :1] * ux[sid] + verts[:, 1:] * uy[sid]
    lo, hi = _boxes(v3, lengths)
    return np.hstack([lo, hi]), v3


def _subset(sh, ks):
    out = {k: sh[k][ks] for k in ('o', 'ux', 'uy', 'closed', 'hw')}
    out['paths'] = [sh['paths'][k] for k in ks]
    out['ids'] = ks
    return out


def _near(sh, grid, lo, hi):
    """The shapes (by their aabb) within reach of the bricks lo..hi."""
    g0, b = grid['g0'], grid['b']
    wlo, whi = g0 + lo * b, g0 + (hi + 1) * b
    rs = (sh['hw'] + grid['margin'] + 0.5 * float(np.linalg.norm(b)))[:, None]
    return np.flatnonzero(
        np.all(sh['aabb'][:, :3] - rs <= whi, axis=1)
        & np.all(sh['aabb'][:, 3:] + rs >= wlo, axis=1)
    )


def _build_all(sh, grid, ks):
    """build_bricks of shapes ks in all the grid: [(lists, rect)], in slabs
    of the grid (along its longest axis) built in threads (numpy releases
    the GIL in most of the work), if there are many points."""
    n = grid['n']
    ax = int(np.argmax(n))
    n_v = sum(len(sh['paths'][k]) for k in ks)
    k = min(_THREADS, int(n[ax]), max(n_v // _PER_THREAD, 1))
    if k == 1:
        rect = (np.zeros(3, np.int64), n - 1)
        return [(build_bricks(_subset(sh, ks), grid), rect)]
    cuts = np.linspace(0, n[ax], k + 1).astype(np.int64)
    rects = []
    for i in range(k):
        lo, hi = np.zeros(3, np.int64), n - 1
        lo[ax], hi[ax] = cuts[i], cuts[i + 1] - 1
        rects.append((lo, hi))

    def build(rect):
        near = np.intersect1d(ks, _near(sh, grid, *rect))
        return build_bricks(_subset(sh, near), grid, rect), rect

    with ThreadPoolExecutor(k) as pool:
        return list(pool.map(build, rects))


class ShapesBricksVisual(Visual):
    """Shapes in any planes, ray-traced through 3D bricks (experimental)."""

    def __init__(self) -> None:
        super().__init__(vcode=VERTEX_SHADER, fcode=FRAGMENT_SHADER)
        self._corner_vbo = gloo.VertexBuffer(_box_template())
        self._draw_mode = 'triangles'
        p = self.shared_program
        p['a_corner'] = self._corner_vbo
        p['u_opacity'] = 1.0
        self.set_gl_state('translucent', depth_test=True)
        self._n = 0
        self._box = None
        self._sh = None
        self._grid = None
        self.last_edit = (
            None  # (edit kind, number of shapes or bricks updated)
        )
        self._cap = 0
        self._top = 0
        self._d = np.zeros((0, 4), np.float32)
        self._bricks = np.zeros((0, 4), np.float32)
        self._tex = self._tex_bricks = self._tex_coarse = None
        self._slab = None
        self._flat_view = False
        p['u_slab'] = (0.0, 0.0, 1.0, 0.0)
        p['u_slab_range'] = (0.0, 0.0)
        p['u_fade'] = 0.0
        p['u_stack'] = (0.0, 0.0, 0.0, 0.0)
        p['u_hw_max'] = 0.0
        p['u_move'] = (0.0, 0.0, 0.0, 0.0)
        p['u_ordered'] = 0.0
        p['u_slab_stack'] = 0.0
        self._move = None  # (shapes dragged, the latest shapes)
        self._settle_timer = None
        self.freeze()

    # --- data

    def set_slab(self, axis=None, lo=0.0, hi=0.0, fade=0.0, flat_view=False):
        """Only draw what is between lo and hi along axis (visual coordinates:
        a vector, or None: all), fading by fade from the middle to the ends.

        flat_view: a 2D view (looking along z): z is drawn with a depth of
        its own, so that the whole grid is in the depth range.
        """
        if axis is not None:
            axis = np.asarray(axis, np.float64)
            axis = axis / np.linalg.norm(axis)
            self._slab = (axis, float(lo), float(hi), float(fade))
        else:
            self._slab = None
        self._flat_view = bool(flat_view)
        self.update()

    def set_planes(self, planes):
        """Set the shapes of each stack of parallel planes.

        planes: (key, matrix, data) for each stack: matrix: 4x4 (orthonormal)
        planes (x, y, z = the offset of each shape) -> visual; data: dict of
        paths ((N, 2) in the planes), closed, fill_color, edge_color,
        edge_width, z (offset of each shape, or None) and sources (the
        arrays the paths come from). Edits of a few shapes (by their
        sources) rebuild only the bricks around them."""
        sh = _gather(planes)
        if self._try_move(sh):
            self.update()
            return
        self._set_shapes(sh)

    def _clear_bricks(self):
        self._box = self._grid = None
        self._d = self._bricks = np.empty((0, 4), np.float32)
        for tex in (self._tex, self._tex_bricks, self._tex_coarse):
            if tex is not None:
                tex.delete()
        self._tex = self._tex_bricks = self._tex_coarse = None

    def _set_shapes(self, sh):
        self._end_move()
        if sh is None:
            self._n = 0
            self._sh = None
            self._clear_bricks()
            self.update()
            return
        if not self._try_incremental(sh):
            self._full(sh)
        self.update()

    # --- drags: shapes translated in their plane are drawn from their
    # existing bricks offset by u_move until they stop moving

    def _try_move(self, sh):
        old = self._sh
        if sh is None or old is None or not self._flat_view:
            return False
        n = len(old['paths'])
        if len(sh['paths']) != n:
            return False
        if not all(
            np.array_equal(sh[k], old[k])
            for k in ('closed', 'hw', 'o', 'ux', 'uy', 'fill', 'edge')
        ):
            return False
        ids = [
            k for k in range(n) if sh['sources'][k] is not old['sources'][k]
        ]
        if not ids:
            return False
        grid = self._grid
        if grid is None or grid['stack'] != 2 or grid['n'][2] != 1:
            return False
        # (float32 data: translations are exact to about 1e-7 of the
        # coordinates; the shapes are rebuilt exactly when they settle)
        tol = 1e-5 * float(np.max(grid['n'] * grid['b']))
        d = None
        for k in ids:
            a, b = old['paths'][k], sh['paths'][k]
            if len(a) != len(b) or not len(a):
                return False
            dk = b[0] - a[0]
            if d is None:
                d = dk
            if np.abs(dk - d).max() > tol or np.abs(b - a - d).max() > tol:
                return False
        d3 = d[0] * sh['ux'][ids[0]] + d[1] * sh['uy'][ids[0]]
        # (staying in the grid)
        box = old['aabb'][ids]
        r = (sh['hw'][ids] + grid['margin'])[:, None]
        g0 = grid['g0']
        g1 = g0 + grid['n'] * grid['b']
        if np.any(box[:, :3] + d3 - r < g0) or np.any(
            box[:, 3:] + d3 + r > g1
        ):
            return False
        if self._move is not None and self._move['ids'] != ids:
            self._flag(self._move['ids'], 0.0)
        self._flag(ids, 1.0)
        self.shared_program['u_move'] = (*d3, 1.0)
        self._move = {'ids': ids, 'latest': sh}
        if self._settle_timer is None:
            from vispy import app

            self._settle_timer = app.Timer(
                interval=0.3, connect=self._settle, iterations=1
            )
        self._settle_timer.stop()
        self._settle_timer.start()
        self.last_edit = ('move', 0)
        return True

    def _flag(self, ids, value):
        """Set the moving flag in the shape rows."""
        tab = self._d[: SHAPE_TEXELS * self._cap].reshape(
            self._cap, SHAPE_TEXELS, 4
        )
        tab[ids, 1, 0] = value
        self._upload(
            SHAPE_TEXELS * min(ids), SHAPE_TEXELS * max(ids) + SHAPE_TEXELS
        )

    def _end_move(self):
        if self._move is None:
            return
        if self._settle_timer is not None:
            self._settle_timer.stop()
        self._flag(self._move['ids'], 0.0)
        self.shared_program['u_move'] = (0.0, 0.0, 0.0, 0.0)
        self._move = None

    def _settle(self, event=None):
        """Build the bricks of the shapes where they were dragged to."""
        if self._move is None:
            return
        self._set_shapes(self._move['latest'])

    def _full(self, sh):
        all_k = np.arange(len(sh['paths']))
        sh['aabb'], v3 = _aabb(sh, all_k)
        n_s = len(sh['paths'])
        stack = _stack(sh)
        cap = n_s + max(64, n_s // 4)

        def texels(outs):
            lists = sum(len(o['segs']) + 2 * len(o['ent'][0]) for o in outs)
            return SHAPE_TEXELS * cap + lists

        # Closed-form texel estimate: size the grid once without sampling
        # trial builds; retry coarser only if the actual build exceeded budget.
        outlines = _outlines(sh)
        levels = 1.5 ** np.arange(12)
        for coarsen in levels:
            grid = make_grid(
                v3, sh['hw'], stack=stack, n_edges=len(v3), coarsen=coarsen
            )
            if coarsen < levels[-1]:
                lists = _estimate_texels(sh, outlines, grid)
                if (SHAPE_TEXELS * cap + lists) * 1.5 > _MAX_TEXELS:
                    continue
            chunks = _build_all(sh, grid, all_k)
            need = texels([o for o, _ in chunks])
            if need * 1.5 <= _MAX_TEXELS:
                break
        n = grid['n']
        self._grid = grid
        self._sh = sh
        self._cap = cap
        self._top = SHAPE_TEXELS * self._cap
        rows = -(-int(need * 1.5) // _TEX_WIDTH) + 1
        self._d = np.zeros((rows * _TEX_WIDTH, 4), np.float32)
        self._bricks = np.zeros((n[2] * n[1] * n[0], 4), np.float32)
        self._write_shapes(np.arange(n_s), upload=False)
        for out, rect in chunks:
            self._append(out, rect, upload=False)
        self._tex = gloo.Texture2D(
            self._d.reshape(rows, _TEX_WIDTH, 4),
            internalformat='rgba32f',
            interpolation='nearest',
        )
        bricks = _rows(self._bricks)
        self._tex_bricks = gloo.Texture2D(
            bricks,
            internalformat='rgba32f',
            interpolation='nearest',
        )
        self._tex_coarse = None
        self._upload_coarse()
        self._sync_march_uniforms(
            self.shared_program, rows, bricks.shape[1::-1]
        )
        self._box = (grid['g0'], grid['g0'] + n * grid['b'])
        self._n = n_s
        self.last_edit = ('full', len(self._bricks))

    def _sync_march_uniforms(self, p, data_rows, bricks_shape):
        grid = self._grid
        n = grid['n']
        p['u_data'] = self._tex
        p['u_tex_shape'] = (_TEX_WIDTH, data_rows)
        p['u_tex_inv'] = (1.0 / _TEX_WIDTH, 1.0 / data_rows)
        p['u_bricks'] = self._tex_bricks
        p['u_bricks_shape'] = bricks_shape
        p['u_bricks_inv'] = (1.0 / bricks_shape[0], 1.0 / bricks_shape[1])
        p['u_margin'] = float(grid['margin'])
        p['u_b'] = grid['b'].astype(np.float32)
        k = grid['stack']
        if k is None:
            p['u_stack'] = (0.0, 0.0, 0.0, 0.0)
        else:
            axis = np.eye(3)[k]
            normals = np.cross(self._sh['ux'], self._sh['uy'])
            grid['exact_stack'] = bool(np.all(np.abs(normals) == axis))
            p['u_stack'] = (*axis, 2.0 if grid['exact_stack'] else 1.0)
        p['u_hw_max'] = float(self._sh['hw'].max(initial=0.0))
        p['u_n'] = n.astype(np.float32)

    def _write_shapes(self, ks, upload=True):
        ks = np.asarray(ks, np.int64)
        if not len(ks):
            return
        sh = self._sh
        tab = self._d[: SHAPE_TEXELS * self._cap].reshape(
            self._cap, SHAPE_TEXELS, 4
        )
        tab[ks, 0] = _balls(sh, ks, self._grid['g0'])
        tab[ks, 1, 0] = 0
        tab[ks, 1, 1] = sh['fill'][ks, 3]
        tab[ks, 1, 2] = sh['edge'][ks, 3]
        tab[ks, 1, 3] = sh['hw'][ks]
        tab[ks, 2, :3] = sh['ux'][ks]
        tab[ks, 2, 3] = sh['closed'][ks]
        tab[ks, 3, :3] = sh['uy'][ks]
        tab[ks, 3, 3] = 0
        tab[ks, 4] = sh['fill'][ks]
        tab[ks, 5] = sh['edge'][ks]
        if upload:
            self._upload(
                SHAPE_TEXELS * int(ks.min()),
                SHAPE_TEXELS * int(ks.max()) + SHAPE_TEXELS,
            )

    def _upload(self, lo, hi):
        r0, r1 = lo // _TEX_WIDTH, (hi - 1) // _TEX_WIDTH + 1
        self._tex.set_data(
            self._d[r0 * _TEX_WIDTH : r1 * _TEX_WIDTH].reshape(
                r1 - r0, _TEX_WIDTH, 4
            ),
            offset=(r0, 0),
        )

    def _append(self, out, rect, upload=True):
        """Write the lists of the bricks of rect (all of them: empty ones
        too) at the top. False: no room."""
        segs = out['segs']
        ent_brick, ent_shape, inside, pos, cnt, ref = out['ent']
        n_e = len(ent_brick)
        o_seg = self._top
        o_ent = o_seg + len(segs)
        end = o_ent + 2 * n_e
        if end > len(self._d):
            return False
        n = self._grid['n']
        k = self._grid['stack']
        off = np.zeros(n_e)
        if k is not None and n_e:
            # a stack: the plane of each entry, from its brick's center along
            # the stack axis; in each brick, by plane, then by shape (a slab
            # along the stack: one run of them, found by a binary search)
            g0, b = self._grid['g0'], self._grid['b']
            cell = (
                ent_brick // (n[0] * n[1]),
                (ent_brick // n[0]) % n[1],
                ent_brick % n[0],
            )[::-1][k]
            off = self._sh['o'][ent_shape, k] - (g0[k] + (cell + 0.5) * b[k])
            order = np.lexsort((-ent_shape, off, ent_brick))
            ent_brick, ent_shape, inside = (
                ent_brick[order],
                ent_shape[order],
                inside[order],
            )
            pos, cnt, ref, off = pos[order], cnt[order], ref[order], off[order]
        d = self._d
        d[o_seg:o_ent] = segs
        ent = d[o_ent:end].reshape(n_e, 2, 4)
        ent[:, 0, 0] = np.where(inside, -(ent_shape + 1), ent_shape + 1)
        ent[:, 0, 1] = pos + o_seg
        ent[:, 0, 2] = cnt
        ent[:, 0, 3] = off
        ent[:, 1, :3] = ref
        ent[:, 1, 3] = 0
        if k is not None and n_e:
            # Mirror each coplanar run when traversing the list backwards
            # so reversing the plane order preserves the coplanar z-order.
            boundaries = (ent_brick[1:] != ent_brick[:-1]) | (
                off[1:] != off[:-1]
            )
            starts = np.flatnonzero(np.r_[True, boundaries])
            ends = np.r_[starts[1:], n_e]
            ent[:, 1, 3] = np.repeat(
                starts + ends - 1, ends - starts
            ) - 2 * np.arange(n_e)
        self._top = end
        # the bricks of rect: their new lists (or none)
        lo, hi = rect
        _, ijk = _expand3(lo[None], hi[None])
        bi = (ijk[:, 2] * n[1] + ijk[:, 1]) * n[0] + ijk[:, 0]
        self._bricks[bi] = (0, 0, -1e30, 1e30)
        if n_e:
            run = np.flatnonzero(np.diff(ent_brick, prepend=-1) != 0)
            counts = np.diff(np.append(run, n_e))
            self._bricks[ent_brick[run], 0] = o_ent + 2 * run
            self._bricks[ent_brick[run], 1] = counts
            if k is not None:
                self._bricks[ent_brick[run], 2] = np.minimum.reduceat(off, run)
                self._bricks[ent_brick[run], 3] = np.maximum.reduceat(off, run)
        if upload and end > o_seg:
            self._upload(o_seg, end)
        return True

    def _upload_coarse(self):
        n = self._grid['n']
        nc = -(-n // 4)
        occ = np.zeros((nc[2] * 4, nc[1] * 4, nc[0] * 4), np.float32)
        occ[: n[2], : n[1], : n[0]] = self._bricks[:, 1].reshape(
            n[2], n[1], n[0]
        )
        occ = occ.reshape(nc[2], 4, nc[1], 4, nc[0], 4).sum((1, 3, 5))
        coarse = np.zeros((int(np.prod(nc)), 4), np.float32)
        coarse[:, 0] = occ.reshape(-1)
        p = self.shared_program
        coarse = _rows(coarse)
        if self._tex_coarse is None:
            self._tex_coarse = gloo.Texture2D(
                coarse, internalformat='rgba32f', interpolation='nearest'
            )
            p['u_coarse'] = self._tex_coarse
        else:
            self._tex_coarse.set_data(coarse)
        cs = coarse.shape[1::-1]
        p['u_coarse_shape'] = cs
        p['u_coarse_inv'] = (1.0 / cs[0], 1.0 / cs[1])
        p['u_nc'] = nc.astype(np.float32)

    def _try_incremental(self, sh):
        old = self._sh
        if old is None or self._grid is None:
            return False
        n_old, n = len(old['paths']), len(sh['paths'])
        if n not in (n_old, n_old + 1) or n > self._cap:
            return False
        m = n_old
        grid = self._grid
        tol = 1e-9 * float(np.max(grid['n'] * grid['b']))
        # (moved to another plane, or a new width or closedness)
        moved = (
            (sh['closed'][:m] != old['closed'][:m])
            | (sh['hw'][:m] != old['hw'][:m])
            | np.any(np.abs(sh['o'][:m] - old['o'][:m]) > tol, axis=1)
            | np.any(np.abs(sh['ux'][:m] - old['ux'][:m]) > 1e-12, axis=1)
            | np.any(np.abs(sh['uy'][:m] - old['uy'][:m]) > 1e-12, axis=1)
        )
        edited = np.array(
            [
                sh['sources'][k] is None
                or sh['sources'][k] is not old['sources'][k]
                for k in range(m)
            ],
            bool,
        )
        changed = np.flatnonzero(edited | moved).tolist()
        if n > m:
            changed.append(m)
        if len(changed) > max(8, n // 64):
            return False
        aabb = np.vstack([old['aabb'][:m], np.full((n - m, 6), np.nan)])
        if changed:
            aabb[changed] = _aabb(sh, changed)[0]
        sh['aabb'] = aabb
        # (the grid stays: strokes within the margin, shapes in the grid,
        # a stack stays one)
        if float(sh['hw'].max(initial=0.0)) * 2.0 > grid['margin'] + 1e-12:
            return False
        k = grid['stack']
        if changed and k is not None:
            nrm = np.cross(sh['ux'][changed], sh['uy'][changed])
            if not np.allclose(np.abs(nrm[:, k]), 1.0, atol=1e-9):
                return False
            if grid['exact_stack'] and not np.all(np.abs(nrm) == np.eye(3)[k]):
                return False
        self.shared_program['u_hw_max'] = float(sh['hw'].max(initial=0.0))
        g0, b, nb = grid['g0'], grid['b'], grid['n']
        reach = sh['hw'] + grid['margin']
        half = 0.5 * float(np.linalg.norm(b))
        if changed:
            box = sh['aabb'][changed]
            r = reach[changed][:, None]
            if np.any(box[:, :3] - r < g0) or np.any(
                box[:, 3:] + r > g0 + nb * b
            ):
                return False
        recolor = np.flatnonzero(
            np.any(sh['fill'][:m] != old['fill'][:m], axis=1)
            | np.any(sh['edge'][:m] != old['edge'][:m], axis=1)
        )
        self._sh = sh
        self._n = n
        if not changed:
            if len(recolor):
                self._write_shapes(recolor)
            self.last_edit = ('incremental', 0)
            return True
        # the bricks around the old and new outlines (of a shape in the same
        # plane: only around its edges that moved, as which bricks are
        # inside it changes only between the old and new edges)
        boxes, rr, olds = [], [], []
        for k in changed:
            pts = None
            if k < m and not moved[k]:
                pts = _moved(
                    old['paths'][k], sh['paths'][k], sh['closed'][k], tol
                )
            if pts is None:
                boxes.append(sh['aabb'][k])
                rr.append(reach[k])
                if k < m:
                    olds.append(k)
            elif len(pts):
                p3 = (
                    sh['o'][k]
                    + pts[:, :1] * sh['ux'][k]
                    + pts[:, 1:] * sh['uy'][k]
                )
                boxes.append(np.r_[p3.min(0), p3.max(0)])
                rr.append(reach[k])
        if olds:
            boxes += list(old['aabb'][olds])
            rr += list(old['hw'][olds] + grid['margin'])
        if not boxes:
            self._write_shapes(sorted(set(changed) | set(recolor.tolist())))
            self.last_edit = ('incremental', 0)
            return True
        boxes = np.vstack(boxes)
        rr = np.asarray(rr, np.float64)[:, None] + half
        ok = np.all(np.isfinite(boxes), axis=1)
        boxes, rr = boxes[ok], rr[ok]
        lo = np.floor((boxes[:, :3] - rr - g0) / b).astype(np.int64).min(0)
        hi = np.floor((boxes[:, 3:] + rr - g0) / b).astype(np.int64).max(0)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, nb - 1)
        if np.prod(hi - lo + 1) > 0.5 * np.prod(nb):
            return False  # (most of the grid: as fast rebuilt, and compact)
        out = build_bricks(
            _subset(sh, _near(sh, grid, lo, hi)), grid, (lo, hi)
        )
        self._write_shapes(sorted(set(changed) | set(recolor.tolist())))
        if not self._append(out, (lo, hi)):
            return False  # (no room: rebuilt)
        n_b = int(np.prod(hi - lo + 1))
        # (the rows of the bricks of rect, in z, y, x order)
        nb = self._grid['n']
        first = int((lo[2] * nb[1] + lo[1]) * nb[0] + lo[0])
        last = int((hi[2] * nb[1] + hi[1]) * nb[0] + hi[0])
        w = min(len(self._bricks), _TEX_WIDTH)
        r0, r1 = first // w, last // w + 1
        rows = _rows(self._bricks[r0 * w : r1 * w])
        if rows.shape[1] < w:  # (one partial row)
            rows = np.pad(rows, ((0, 0), (0, w - rows.shape[1]), (0, 0)))
        self._tex_bricks.set_data(rows, offset=(r0, 0))
        self._upload_coarse()
        self.last_edit = ('incremental', n_b)
        return True

    @property
    def n_shapes(self):
        return self._n

    def _prepare_transforms(self, view) -> None:
        pass

    def _prepare_draw(self, view):
        return True

    def draw(self):
        if not self.visible or not self._n:
            return
        vis_to_fb = _matrix(
            self.transforms.get_transform('visual', 'framebuffer')
        )
        fb_to_render = _matrix(self.transforms.framebuffer_transform)
        flat_depth = (
            float(_project(vis_to_fb, [[0.0, 0.0, 0.0]])[0, 2])
            if self._flat_view
            else 2.0
        )

        filters = [
            f
            for f in [*self._vshare.filters, *self._filters]
            if isinstance(f, Alpha)
        ]
        alphas = [f.alpha for f in filters]
        opacity = float(np.prod(alphas))
        for f in filters:
            f.fshader['alpha'] = 1.0
        try:
            self._draw_march(vis_to_fb, fb_to_render, opacity, flat_depth)
        finally:
            for f, a in zip(filters, alphas, strict=True):
                f.fshader['alpha'] = float(a)

    def _draw_march(self, vis_to_fb, fb_to_render, opacity, flat_depth):
        lo, hi = self._box
        if self._flat_view:
            kz = 1.0 / max(hi[2] - lo[2], 1e-30)
            vis_to_fb = vis_to_fb.copy()
            vis_to_fb[:, 2] = 0
            vis_to_fb[2, :] = (0, 0, kz, -kz * (lo[2] + hi[2]) / 2)
        vis_to_render = fb_to_render @ vis_to_fb
        p = self.shared_program
        # the anchor: near the view (the center of the framebuffer, at the
        # depth of the grid), in the grid; as a brick and a fraction of it
        grid = self._grid
        fb_c = np.linalg.inv(fb_to_render) @ np.array([0.0, 0.0, 0.0, 1.0])
        z_c = _project(vis_to_fb, 0.5 * (lo + hi)[None])[0, 2]
        q = np.linalg.inv(vis_to_fb) @ np.array(
            [*(fb_c[:2] / fb_c[3]), z_c, 1]
        )
        anchor = np.clip(q[:3] / q[3], lo, hi)
        if not np.all(np.isfinite(anchor)):
            anchor = 0.5 * (lo + hi)
        f = (anchor - grid['g0']) / grid['b']
        ca = np.clip(np.floor(f), 0, grid['n'] - 1)
        p['u_ca'] = ca.astype(np.float32)
        p['u_fa'] = (f - ca).astype(np.float32)
        p['u_lo'] = (lo - anchor).astype(np.float32)
        p['u_hi'] = (hi - anchor).astype(np.float32)
        # relative to the anchor (in float64, then float32)
        to_anchor = np.eye(4)
        to_anchor[:3, 3] = anchor
        a_fb = _project(vis_to_fb, anchor[None])[0]
        from_fb_anchor = np.eye(4)
        from_fb_anchor[:3, 3] = -a_fb
        rel_to_fb = from_fb_anchor @ vis_to_fb @ to_anchor
        p['u_vis_to_render'] = (vis_to_render @ to_anchor).T.astype(np.float32)
        p['u_vis_to_fb'] = rel_to_fb.T.astype(np.float32)
        rel_to_vis = np.linalg.inv(rel_to_fb)
        p['u_fb_to_vis'] = rel_to_vis.T.astype(np.float32)
        p['u_affine_px'] = (
            float(np.linalg.norm(rel_to_vis[:3, 0] / rel_to_vis[3, 3]))
            if not np.any(rel_to_vis[3, :3])
            else 0.0
        )
        p['u_fb_anchor'] = a_fb.astype(np.float32)
        p['u_flat_depth'] = flat_depth
        dz = 0.5 * (1.0 - a_fb[2]) if a_fb[2] < 0.5 else -0.5 * (1.0 + a_fb[2])
        p['u_dz'] = float(dz) or 0.5
        p['u_ordered'] = 1.0 + self._one_plane_in_slab()
        k = grid['stack']
        p['u_slab_stack'] = float(
            self._slab is not None
            and k is not None
            and bool(np.isclose(self._slab[0][k], 1.0))
        )
        if self._slab is None:
            p['u_slab'] = (0.0, 0.0, 1.0, 0.0)
        else:
            axis, s_lo, s_hi, fade = self._slab
            s_a = float(axis @ anchor)
            p['u_slab'] = (*axis.astype(np.float32), 1.0)
            p['u_slab_range'] = (s_lo - s_a, s_hi - s_a)
            p['u_fade'] = fade
        # back faces (one per pixel, the eye inside too)
        c = 0.5 * (lo + hi)
        eps = 1e-3 * float(np.max(hi - lo))
        pts = c + np.vstack([np.zeros(3), np.eye(3) * eps])
        mapped = _project(vis_to_render, pts)
        det = np.linalg.det(mapped[1:] - mapped[0])
        p['u_opacity'] = opacity
        with self.update_gl_state(
            cull_face=True,
            front_face='ccw' if det > 0 else 'cw',
            depth_func='lequal',
        ):
            super().draw()

    def _one_plane_in_slab(self):
        """Whether the slab meets at most one plane of the stack (normal to
        it): then the shapes it shows are all in one plane."""
        grid, slab = self._grid, self._slab
        if slab is None or grid['planes'] is None:
            return False
        axis, lo, hi, _ = slab
        if not np.isclose(abs(axis[grid['stack']]), 1.0):
            return False
        u = grid['planes']
        return (
            int(np.searchsorted(u, hi, 'right') - np.searchsorted(u, lo)) <= 1
        )

    def _compute_bounds(self, axis, view):
        return None
