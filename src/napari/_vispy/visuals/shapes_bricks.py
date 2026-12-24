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
from itertools import pairwise

import numpy as np
from vispy import gloo
from vispy.geometry import create_cube
from vispy.visuals import Visual
from vispy.visuals.filters import Alpha
from vispy.visuals.filters.clipping_planes import PlanesClipper

from napari._vispy.utils.gl import get_max_texture_sizes
from napari._vispy.visuals import _shapes_bricks_lod as lod
from napari._vispy.visuals._shapes_bricks_shader import (
    FRAGMENT_SHADER,
    MID_PAIR,
    SHAPE_TEXELS,
    VERTEX_SHADER,
)
from napari.layers.shapes._shapes_utils import point_segment_distance

_TEX_WIDTH = 4096
_BRICKS = 32  # along the longest side
_PAD = 0.05  # room around the shapes for edits (of their size)
_EDGES = 8  # (stacks) edges per brick, in each plane
_MAX_BRICKS = 1 << 21
_THREADS = min(8, os.cpu_count() or 1)  # building the bricks
_PER_THREAD = 25000  # points, at least, per thread of building
# texels of data: 16384 rows (1 GiB), the most that many GPUs allow. Indices
# are float32, exact up to 2**24: the lists of bricks are at pairs of texels,
# counted from the middle, and their segments at most _FAR before them.
_MAX_TEXELS = _TEX_WIDTH << 14
_FAR = (1 << 24) - 4 * _TEX_WIDTH
_FILL = 0.8  # of them, at most, as estimated
# stacks of planes: planes per brick along the stack; the shapes of one
# plane (a brick of one plane, or a slab thinner than the planes' spacing)
# composited in their order, front to back, without sorting
_STACK_PLANES = 2
# stacks: the bricks of an edge reach less far along the stack axis (this
# much of the margin, beyond the half width), so that a brick seldom lists
# the shapes of the planes of its neighbours
_STACK_MARGIN = 0.25
_MOST_EDITS = 256  # builds whose coverage is kept, to recolor the averages
_LOD = True  # draw averages where a pixel is larger than a brick


# Vispy supplies outward-facing triangles for a cube centered at zero.
_cube, _faces, _ = create_cube()
_PROXY_VERTICES = 0.5 * (_cube['position'][_faces.ravel()] + 1.0)


def flatten(paths):
    """Vertices (float64) and number of vertices of each path."""
    lengths = np.array([len(p) for p in paths], dtype=np.int64)
    if not len(paths):
        return np.zeros((0, 2)), lengths
    return np.concatenate(paths).astype(np.float64, copy=False), lengths


def _path_edges(lengths):
    """Per-path start indices and the next vertex for each closed outline."""
    ends = np.cumsum(lengths)
    starts = ends - lengths
    next_vertex = np.arange(1, ends[-1] + 1)
    next_vertex[ends - 1] = starts
    return starts, next_vertex


def _edge_kinds(verts, nxt, sid, valid, closed):
    """Kind of the edge from each vertex to the next one of its shape.

    0: no edge, 1: fill only, 2: fill and stroke. Edges that appear twice
    in a closed shape (the bridges to holes) are not stroked: with an even number
    of them, all are 1 (and are left out of the cells: they cross any
    segment an even number of times), with an odd number, all but one. If
    that leaves no edge to a shape (a line, out and back), all are stroked.
    """
    a_all, b_all = verts, verts[nxt]
    valid &= np.any(a_all != b_all, axis=1)
    kind = 2.0 * valid
    # Duplicate edges (either direction, same shape): hash the edges, then
    # compare exactly only those whose hashes collide.
    cand = np.flatnonzero(valid & closed[sid])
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
        order = np.argsort(h, kind='stable')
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
            stroked = np.bincount(sid[kind > 1.5], minlength=len(closed))
            kind[valid & (stroked[sid] == 0)] = 2.0
    return kind


def _matrix(transform):
    """4x4 (column vectors) of a linear (projective) vispy transform."""
    return np.asarray(transform.map(np.eye(4)), np.float64).T


def _project(matrix, pts):
    """(N, 3) points through a 4x4 (homogeneous) matrix."""
    q = np.asarray(pts, np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    w = np.asarray(pts, np.float64) @ matrix[3, :3] + matrix[3, 3]
    return q / w[:, None]


def _rows(a, width=None):
    """(n, 4) texels -> rows of at most _TEX_WIDTH (zero padded)."""
    w = width if width is not None else min(len(a), _TEX_WIDTH) or 1
    h = -(-len(a) // w) or 1
    out = np.zeros((h * w, 4), np.float32)
    out[: len(a)] = a
    return out.reshape(h, w, 4)


def _octahedral(normals):
    """Unit vectors (n, 3) as (n, 2) points of an unfolded octahedron."""
    x, y, z = (normals / np.abs(normals).sum(1)[:, None]).T
    fx = np.where(x >= 0, 1.0, -1.0) * (1 - np.abs(y))
    fy = np.where(y >= 0, 1.0, -1.0) * (1 - np.abs(x))
    return np.column_stack([np.where(z < 0, fx, x), np.where(z < 0, fy, y)])


def _runs(counts):
    """Runs of counts elements each, one after the other: the run of each
    element, and its position in the run."""
    run = np.repeat(np.arange(len(counts)), counts)
    return run, np.arange(len(run)) - np.repeat(
        np.cumsum(counts) - counts, counts
    )


def _brick_index(ijk, n):
    """Position in the list of bricks (z, y, x order) of bricks (..., 3)."""
    return (ijk[..., 2] * n[1] + ijk[..., 1]) * n[0] + ijk[..., 0]


def _brick_ijk(index, n):
    """(N, 3) bricks (x, y, z) at positions in the list of bricks."""
    return np.column_stack(np.unravel_index(index, n[::-1])[::-1])


def _region(rect):
    """The bricks of rect (lo, hi: inclusive), as slices along z, y, x."""
    return tuple(slice(i, j + 1) for i, j in zip(*rect, strict=True))[::-1]


def _to_3d(sh, ks, pts):
    """(N, 2) points in the planes of shapes ks (one each, or one for all)
    -> (N, 3)."""
    return sh['o'][ks] + pts[:, :1] * sh['ux'][ks] + pts[:, 1:] * sh['uy'][ks]


def _expand3(lo, hi):
    """All the integer points of the boxes lo..hi (inclusive): (item, ijk)."""
    dims = np.maximum(hi - lo + 1, 0)
    item, local = _runs(dims.prod(1))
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
    item, local = _runs(dims[:, p] * dims[:, q])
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
    r, step = _runs(np.maximum(i1 - i0 + 1, 0))
    ijk = np.empty((len(r), 3), np.int64)
    ijk[:, s] = i0[r] + step
    ijk[:, p] = row[p][r]
    ijk[:, q] = row[q][r]
    return item[r], ijk


def make_grid(
    v3,
    hw,
    *,
    stack=None,
    coarsen=1.0,
):
    """Bricks (size b (x, y, z), from g0 to g1, n along x, y, z) around points
    v3, with room for edits (_PAD).

    stack: (axis, offsets) of shapes in planes normal to an axis: bricks one
    plane spacing thick along it (at most as thick as wide), the planes in
    their middle (a 2D view along the axis then meets one plane per brick),
    and across it, narrower bricks for more edges per plane (about _EDGES
    per brick). coarsen: wider bricks (across a stack, else all).
    """
    lo3, hi3 = v3.min(0), v3.max(0)
    size = float((hi3 - lo3).max()) or 1.0
    pad = _PAD * size
    b0 = size / _BRICKS
    b = np.full(3, b0 * (1.0 if stack is not None else coarsen))
    across = b0
    if stack is not None:
        k, offsets = stack
        # (the offsets of the planes, sorted)
        planes = u = np.unique(np.round(np.asarray(offsets, np.float64), 9))
        o2 = [i for i in range(3) if i != k]
        area = float(np.prod(np.maximum(hi3[o2] - lo3[o2], 1e-3 * size)))
        per_plane = max(len(v3) / len(u), 1.0)
        across = float(
            np.clip(np.sqrt(area * _EDGES / per_plane), b0 / 64, b0)
        )
        # (not much smaller than the strokes reach (with the margin: 3 half
        # widths), or each edge is in the lists of many bricks)
        across = max(across, min(4.5 * float(np.max(hw, initial=0.0)), b0))
    # (less in narrow bricks, at most a quarter of them, as each lists all the
    # edges within it; at least the widest stroke: see the ownership of
    # strokes in the fragment shader)
    margin = max(
        min(0.25 * across, 0.125 * max(across, 0.5 * b0)),
        2.0 * float(np.max(hw, initial=0.0)),
    )
    rmax = float(np.max(hw, initial=0.0)) + margin
    g0 = lo3 - pad - rmax - 1e-6 * size
    flat = None
    if stack is None:
        planes = None
    else:
        if len(u) > 1:
            s = float(np.clip(np.diff(u).min(), b0 / 8, b0))
            # (_STACK_PLANES planes per brick, the boundaries between them)
            b[k] = max(min(_STACK_PLANES * s, b0), s)
            m = np.ceil((u[0] - 0.5 * s - g0[k]) / b[k])
            g0[k] = u[0] - 0.5 * s - m * b[k]
        b[o2] = coarsen * across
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
        'g1': g0 + n * b,
        'b': b,
        'n': n,
        'margin': margin,
        'margin0': margin,  # (as built: see _margin_left)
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
    edge, step = _runs(cnt)
    pt = sel[i0[edge] + step]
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
    first, nxt = _path_edges(lengths)
    sid = np.repeat(np.arange(n_s), lengths)
    valid = np.ones(len(verts), bool)
    valid[(first + lengths - 1)[~closed]] = False
    kind = _edge_kinds(verts, nxt, sid, valid, closed)
    v3 = _to_3d(shapes, sid, verts)

    # --- edges (stroked; fill-only bridge pairs cancel) -> bricks nearby:
    # within reach of the brick. In a plane across the bricks (a stack), the
    # reference point is in the brick, and so are the edges between it and
    # any point there. Else it may be outside: within reach exactly along
    # the thinnest axis, and across it, from the center less half the diagonal
    e = np.flatnonzero(kind > 1.5)
    a3, b3 = v3[e], v3[nxt[e]]
    ks = grid.get('stack')
    k = int(np.argmin(b)) if ks is None else ks
    o2 = [i for i in range(3) if i != k]
    # (candidates: the bricks whose box, grown by that, meets the edge)
    grow = np.repeat(reach[sid[e]][:, None], 3, axis=1)
    if ks is None:
        grow[:, o2] += 0.5 * float(np.linalg.norm(b[o2]))
    else:
        # (along the stack, less far)
        reach_s = (hw + grid['kmargin'])[sid[e]]
        grow[:, ks] = np.minimum(grow[:, ks], reach_s)
    grow += 1e-7 * float(np.max(n * b))
    item, ijk = _edge_bricks(a3, b3, grow, g0, b, rlo, rhi, o2[0])
    if ks is None:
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
            point_segment_distance(cen[:, o2], ai[:, o2], bi[:, o2])
            - 0.5 * float(np.linalg.norm(b[o2])),
            0.0,
        )
        ok = dk**2 + dx**2 <= reach[sid[e]][item] ** 2
        item, ijk = item[ok], ijk[ok]
    brick_e = _brick_index(ijk, n)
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
    brick_s = _brick_index(ijk2, n)

    # --- entries: (brick, shape), by brick, then by shape (the ids are
    # increasing: the same order), segments sorted with them
    key_e = brick_e * n_s + sid[pe]
    by_key = np.argsort(key_e, kind='stable')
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
    # the reference point: the brick center projected onto the plane, moved
    # slightly, as edges often go exactly through the centers of bricks (and
    # rounding would then tell which side the point is on)
    cen_e = g0 + (_brick_ijk(ent_brick, n) + 0.5) * b
    rel = cen_e - o[ent_local]
    ref = np.column_stack(
        [(rel * ux[ent_local]).sum(1), (rel * uy[ent_local]).sum(1)]
    )
    nudge = float(b.min()) * np.array([0.0137, 0.0059])
    ref += nudge
    fe = np.flatnonzero(kind > 0)
    inside = _inside(
        ref, ent_local, verts[fe], verts[nxt[fe]], sid[fe], closed
    )
    keep = inside | (cnt > 0)
    if ks is None:
        # (only the shapes whose plane, and bounding box, come within reach of
        # the brick: the edges were found around its center, more widely)
        box = 0.5 * b + reach[ent_local][:, None]
        off = np.abs((rel * nrm[ent_local]).sum(1))
        keep &= off <= (np.abs(nrm[ent_local]) * box).sum(1)
        keep &= np.all(slo[ent_local] <= cen_e + box, axis=1)
        keep &= np.all(shi[ent_local] >= cen_e - box, axis=1)
    ent_brick, ent_local = ent_brick[keep], ent_local[keep]
    pos, cnt, ref, inside = pos[keep], cnt[keep], ref[keep], inside[keep]
    # (from the brick center: the reference point; from it: the segments,
    # so that all stays small, for precision)
    rel = rel[keep]
    nk = nrm[ent_local]
    ref3 = -(rel * nk).sum(1)[:, None] * nk
    ref3 += nudge[0] * ux[ent_local] + nudge[1] * uy[ent_local]
    seg_ent, step = _runs(cnt)
    first_seg = np.cumsum(cnt) - cnt
    src = pe[pos[seg_ent] + step]
    r2 = ref[seg_ent]
    segs = np.hstack([verts[src] - r2, verts[nxt[src]] - r2]).astype(
        np.float32
    )
    # (nearest to the reference point first: see the early exit in the fragment shader;
    # one key, the entry + the distance scaled to [0, 1))
    dist = point_segment_distance(
        np.zeros(2), segs[:, :2].astype(np.float64), segs[:, 2:]
    )
    key = seg_ent + dist / (1.0001 * dist.max(initial=0.0) + 1e-300)
    segs = segs[np.argsort(key, kind='stable')]
    out = {
        'segs': segs,
        'ent': (ent_brick, ids[ent_local], inside, first_seg, cnt, ref3),
    }
    if 'fill' in shapes:
        out['cover'] = lod.coverage(shapes, grid, out, ent_local)
    return out


def _boxes(points, lengths):
    """(lo, hi) of the runs of points (lengths each, none empty)."""
    first = np.cumsum(lengths) - lengths
    return (
        np.minimum.reduceat(points, first, axis=0),
        np.maximum.reduceat(points, first, axis=0),
    )


def _gather(planes):
    """Per-shape arrays of all the stacks, and their sources, in draw order."""
    cols = {k: [] for k in ('o', 'ux', 'uy', 'closed', 'hw', 'fill', 'edge')}
    paths, sources, order = [], [], []
    for matrix, data in planes:
        m = np.asarray(matrix, np.float64)
        ps = data['paths']
        k = len(ps)
        org = (
            m @ np.column_stack([np.zeros((k, 2)), data['z'], np.ones(k)]).T
        ).T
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
        paths += [
            q if q.dtype == np.float64 else q.astype(np.float64) for q in ps
        ]
        sources += data['sources']
        order += list(data['order'])
    if not paths:
        return None
    sh = {k: np.concatenate(v) for k, v in cols.items()}
    if len(planes) > 1:
        by_order = np.argsort(order, kind='stable')
        sh = {k: v[by_order] for k, v in sh.items()}
        paths = [paths[i] for i in by_order]
        sources = [sources[i] for i in by_order]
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
    lo, hi = _boxes(verts, lengths)
    mid = 0.5 * (lo + hi)
    d2 = ((verts - np.repeat(mid, lengths, axis=0)) ** 2).sum(1)
    radius = np.sqrt(np.maximum.reduceat(d2, np.cumsum(lengths) - lengths))
    return np.column_stack([_to_3d(sh, ks, mid) - g0, radius + sh['hw'][ks]])


def _outlines(sh):
    """Per shape: (vertex count, perimeter, in-plane width & height)."""
    verts, lengths = flatten(sh['paths'])
    first, nxt = _path_edges(lengths)
    diff = verts[nxt] - verts
    per = np.add.reduceat(np.sqrt((diff * diff).sum(1)), first)
    lo, hi = _boxes(verts, lengths)
    return lengths, per, hi - lo


def _estimate_texels(sh, outlines, grid):
    """Closed-form estimate of brick list texels for sizing the grid once."""
    lengths, per, wh = outlines
    b, hw = grid['b'], sh['hw']
    reach = hw + grid['margin']
    k = grid['stack']
    if k is not None:
        # (an edge meets the grown bricks of an area: the square of their
        # side, and that side times the edge's extent along both axes)
        o2 = [i for i in range(3) if i != k]
        side = float(np.sqrt(np.prod(b[o2]))) + 2 * reach
        # (in the bricks of neighbouring planes too, if any)
        deep = 1.0
        if grid['n'][k] > 1:
            deep += 2.0 * np.minimum(hw + grid['kmargin'], reach) / b[k]
        unit = float(np.prod(b[o2])) / deep
        around = 4 / np.pi * side * per
        end = side**2
        inner = wh.prod(1)
        box = (wh[:, 0] + side) * (wh[:, 1] + side)
    else:
        k = int(np.argmin(b))
        o2 = [i for i in range(3) if i != k]
        rho = reach + 0.5 * float(np.linalg.norm(b[o2]))
        unit = float(np.prod(b))
        around = np.pi * rho**2 * per
        end = 4 / 3 * np.pi * rho**3
        thick = (np.abs(np.cross(sh['ux'], sh['uy'])) * b).sum(1)
        inner = wh.prod(1) * thick
        box = (wh[:, 0] + 2 * rho) * (wh[:, 1] + 2 * rho)
        box = box * np.maximum(2 * rho, thick)
    segs = around + lengths * end
    ents = np.minimum(around + end + np.where(sh['closed'], inner, 0.0), box)
    return float(((segs + 2 * ents) / unit).sum())


def _aabb(sh, ks):
    """Bounding boxes (3D) of shapes ks (lo, hi: (n, 6)) and their points."""
    ks = np.asarray(ks, np.int64)
    verts, lengths = flatten([sh['paths'][k] for k in ks])
    sid = ks[np.repeat(np.arange(len(ks)), lengths)]
    v3 = _to_3d(sh, sid, verts)
    lo, hi = _boxes(v3, lengths)
    return np.hstack([lo, hi]), v3


def _dirty_boxes(old, sh, changed, moved, margin, tol):
    """Boxes (lo, hi: (n, 6)) around what changed in the old and new shapes,
    including what is within reach of their strokes. moved: the old shapes
    now in another plane, or with a new width or closedness."""
    boxes = [np.zeros((0, 6))]

    def add(box, hw):
        reach = hw + margin
        boxes.append(np.r_[box[:3] - reach, box[3:] + reach])

    for k in changed:
        is_old = k < len(moved)
        pts = None
        if is_old and not moved[k]:
            # (in the same plane: only around its edges that moved, as which
            # bricks are inside it changes only between the old and new ones)
            pts = _moved(old['paths'][k], sh['paths'][k], sh['closed'][k], tol)
        if pts is None:
            add(sh['aabb'][k], sh['hw'][k])
            if is_old:
                add(old['aabb'][k], old['hw'][k])
        elif len(pts):
            p3 = _to_3d(sh, k, pts)
            add(np.r_[p3.min(0), p3.max(0)], sh['hw'][k])
    return np.vstack(boxes)


_PER_SHAPE = ('o', 'ux', 'uy', 'closed', 'hw', 'fill', 'edge')


def _subset(sh, ks):
    out = {k: sh[k][ks] for k in _PER_SHAPE}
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


def _build_all(sh, grid, v3):
    """Build all shapes in the grid: [(lists, rect)], in slabs
    of the grid (along its longest axis) with about as many points each,
    built in threads (numpy releases the GIL in most of the work), if there
    are many points."""
    n = grid['n']
    ax = int(np.argmax(n))
    n_v = len(v3)
    k = min(_THREADS, int(n[ax]), max(n_v // _PER_THREAD, 1))
    if k == 1:
        rect = (np.zeros(3, np.int64), n - 1)
        return [(build_bricks(sh, grid), rect)]
    at = np.partition(v3[:, ax], cuts := np.arange(1, k) * n_v // k)[cuts]
    cuts = np.round((at - grid['g0'][ax]) / grid['b'][ax]).astype(np.int64)
    cuts = np.unique(np.concatenate([[0], cuts, [n[ax]]]))
    rects = []
    for start, stop in pairwise(cuts):
        lo, hi = np.zeros(3, np.int64), n - 1
        lo[ax], hi[ax] = start, stop - 1
        rects.append((lo, hi))

    def build(rect):
        near = _near(sh, grid, *rect)
        return build_bricks(_subset(sh, near), grid, rect), rect

    with ThreadPoolExecutor(k) as pool:
        return list(pool.map(build, rects))


class ShapesBricksVisual(Visual):
    """Shapes in any planes, ray-traced through 3D bricks (experimental)."""

    def __init__(self) -> None:
        super().__init__(vcode=VERTEX_SHADER, fcode=FRAGMENT_SHADER)
        self._draw_mode = 'triangles'
        p = self.shared_program
        p['a_corner'] = gloo.VertexBuffer(_PROXY_VERTICES)
        self.set_gl_state('translucent', depth_test=True)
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
        self._leaves = self._tex_lod = None
        # what covers the bricks: (coverage, region) of each build, in order
        # (None: too many)
        self._covers = []
        self._dead = None  # which rows are of deleted shapes (None: none)
        self._slab = None
        self._flat_view = False
        p['u_slab_range'] = (0.0, 0.0)
        p['u_fade'] = 0.0
        p['u_move'] = (0.0, 0.0, 0.0, 0.0)
        self._move = None  # (shapes dragged, the latest shapes)
        self._settle_timer = None
        self._clipper = PlanesClipper()
        self._clip_function = None
        self.freeze()

    def attach(self, filt, view=None):
        """Attach a filter. Clipping planes cut the shapes in the fragment
        shader, not the box around them that is drawn."""
        if isinstance(filt, PlanesClipper):
            self._clipper = filt
        else:
            super().attach(filt, view)

    # --- data

    def set_slab(self, limits=None, fade=0.0, flat_view=False):
        """Only draw what is within limits (lo, hi) along z (None: all),
        fading by fade from the middle to the ends.

        flat_view: a 2D view (looking along z): z is drawn with a depth of
        its own, so that the whole grid is in the depth range.
        """
        self._slab = None if limits is None else (*limits, fade)
        self._flat_view = bool(flat_view)
        if not flat_view:
            # (a drag is only drawn right looking along z)
            self._settle()
        self.update()

    def set_planes(self, planes):
        """Set the shapes of each stack of parallel planes.

        planes: (matrix, data) for each stack: matrix: 4x4 (orthonormal)
        planes (x, y, z = the offset of each shape) -> visual; data: dict of
        paths ((N, 2) in the planes, N > 1), closed, fill_color, edge_color,
        edge_width, z (offset of each shape), order (its place in the draw
        order of all the stacks, bottom first) and sources (the arrays the
        paths come from). Edits of a few shapes (by their sources) rebuild
        only the bricks around them."""
        sh = _gather(planes)
        if self._try_move(sh):
            self.update()
            return
        self._set_shapes(sh)

    def _clear_bricks(self):
        self._grid = None
        self._d = self._bricks = np.empty((0, 4), np.float32)
        for tex in (
            self._tex,
            self._tex_bricks,
            self._tex_coarse,
            self._tex_lod,
        ):
            if tex is not None:
                tex.delete()
        self._tex = self._tex_bricks = self._tex_coarse = None
        self._leaves = self._tex_lod = None
        self._covers, self._dead = [], None

    def _with_deleted(self, sh):
        """sh with the rows of the deleted shapes kept, but transparent (so
        that the lists of the bricks stay right), and which those are; None:
        too much changed."""
        old, dead = self._sh, self._dead
        if old is None:
            return None
        m = len(old['paths'])
        rows = np.arange(m) if dead is None else np.flatnonzero(~dead)
        n = len(sh['paths'])
        if n < len(rows):
            row_of = {id(old['sources'][k]): k for k in rows.tolist()}
            rows = np.array([row_of.get(id(s), -1) for s in sh['sources']])
            if rows[0] < 0 or np.any(np.diff(rows) <= 0) or 2 * n < m:
                return None
        elif n > len(rows) + 1:
            return None
        elif dead is None:
            return sh, None
        # (at most one new shape, on top)
        rows = np.append(rows, np.arange(m, m + n - len(rows)))
        total = max(m, int(rows[-1]) + 1)
        dead = np.ones(total, bool)
        dead[rows] = False
        out = {}
        for k in _PER_SHAPE:
            out[k] = np.empty((total, *sh[k].shape[1:]), sh[k].dtype)
            out[k][:m] = old[k]
            out[k][rows] = sh[k]
        out['fill'][dead, 3] = out['edge'][dead, 3] = 0
        for k in ('paths', 'sources'):
            out[k] = [*old[k], *[None] * (total - m)]
            for row, value in zip(rows.tolist(), sh[k], strict=True):
                out[k][row] = value
        return out, dead

    def _set_shapes(self, sh):
        self._end_move()
        if sh is None:
            self._sh = None
            self._clear_bricks()
            self.update()
            return
        kept = self._with_deleted(sh)
        if kept is not None and self._try_incremental(kept[0]):
            self._dead = kept[1]
        else:
            self._full(sh)
        self.update()

    # --- drags: shapes translated in their plane are drawn from their
    # existing bricks offset by u_move until they stop moving

    def _try_move(self, sh):
        old = self._sh
        if sh is None or old is None or not self._flat_view:
            return False
        latest = sh
        if self._dead is not None:
            kept = self._with_deleted(sh)
            if kept is None or not np.array_equal(kept[1], self._dead):
                return False
            sh = kept[0]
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
        if grid['stack'] != 2 or grid['n'][2] != 1:
            return False
        # (float32 data: translations are exact to about 1e-7 of the
        # coordinates; the shapes are rebuilt exactly when they settle)
        tol = 1e-5 * float(np.max(grid['n'] * grid['b']))
        d = None
        for k in ids:
            a, b = old['paths'][k], sh['paths'][k]
            if len(a) != len(b):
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
        if np.any(box[:, :3] + d3 - r < grid['g0']) or np.any(
            box[:, 3:] + d3 + r > grid['g1']
        ):
            return False
        if self._move is None or self._move['ids'] != ids:
            if self._move is not None:
                self._flag(self._move['ids'], 0.0)
            self._flag(ids, 1.0)
        self.shared_program['u_move'] = (*d3, 1.0)
        self._move = {'ids': ids, 'latest': latest}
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
        self._shape_table()[ids, 1, 0] = value
        self._upload_shapes(ids)

    def _end_move(self):
        if self._move is None:
            return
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
        gpu_rows = get_max_texture_sizes()[0] or 1 << 14
        most = min(_MAX_TEXELS, gpu_rows * _TEX_WIDTH)

        def texels(outs):
            lists = sum(len(o['segs']) + 2 * len(o['ent'][0]) for o in outs)
            return SHAPE_TEXELS * cap + lists

        # Closed-form texel estimate: size the grid once without sampling
        # trial builds; retry coarser only if the actual build exceeded budget.
        outlines = _outlines(sh)
        levels = 1.5 ** np.arange(12)
        for coarsen in levels:
            grid = make_grid(v3, sh['hw'], stack=stack, coarsen=coarsen)
            if coarsen < levels[-1]:
                lists = _estimate_texels(sh, outlines, grid)
                if SHAPE_TEXELS * cap + lists > _FILL * most:
                    continue
            chunks = _build_all(sh, grid, v3)
            need = texels([o for o, _ in chunks])
            if need <= most - _TEX_WIDTH:
                break
        n = grid['n']
        self._grid = grid
        self._sh = sh
        self._dead = None
        sh['reach'] = sh['hw'] + grid['margin']
        self._cap = cap
        self._top = SHAPE_TEXELS * self._cap
        # (room for the lists of edited bricks)
        room = min(int(need * 1.5) + _TEX_WIDTH, most)
        rows = -(-room // _TEX_WIDTH)
        self._d = np.zeros((rows * _TEX_WIDTH, 4), np.float32)
        self._bricks = np.zeros((n[2] * n[1] * n[0], 4), np.float32)
        self._leaves = self._tex_lod = None
        self._covers = []
        self._write_shapes(np.arange(n_s), upload=False)
        for out, rect in chunks:
            self._append(out, rect, upload=False)
        self._average(self._covers)
        self._tex = self._new_texture(
            'data', 'tex', self._d.reshape(rows, _TEX_WIDTH, 4)
        )
        self._tex_bricks = self._new_texture(
            'bricks', 'bricks', _rows(self._bricks)
        )
        self._tex_coarse = None
        self._upload_coarse()
        self._sync_grid_uniforms()
        self.last_edit = ('full', len(self._bricks))

    def _new_texture(self, name, prefix, rows):
        texture = gloo.Texture2D(
            rows, internalformat='rgba32f', interpolation='nearest'
        )
        height, width = rows.shape[:2]
        p = self.shared_program
        p[f'u_{name}'] = texture
        p[f'u_{prefix}_width'] = width
        p[f'u_{prefix}_inv'] = (1.0 / width, 1.0 / height)
        return texture

    def _sync_grid_uniforms(self):
        p = self.shared_program
        grid = self._grid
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
        p['u_n'] = grid['n'].astype(np.float32)

    def _shape_table(self):
        """The rows of the shapes: a view of the data."""
        return self._d[: SHAPE_TEXELS * self._cap].reshape(
            self._cap, SHAPE_TEXELS, 4
        )

    def _upload_shapes(self, ks):
        self._upload(
            SHAPE_TEXELS * int(np.min(ks)),
            SHAPE_TEXELS * (int(np.max(ks)) + 1),
        )

    def _write_colors(self, ks):
        sh, tab = self._sh, self._shape_table()
        tab[ks, 1, 1] = sh['fill'][ks, 3]
        tab[ks, 1, 2] = sh['edge'][ks, 3]
        tab[ks, 4] = sh['fill'][ks]
        tab[ks, 5] = sh['edge'][ks]

    def _write_shapes(self, ks, upload=True):
        sh, tab = self._sh, self._shape_table()
        tab[ks, 0] = _balls(sh, ks, self._grid['g0'])
        tab[ks, 1, 0] = 0
        tab[ks, 1, 3] = sh['hw'][ks]
        tab[ks, 2, :3] = sh['ux'][ks]
        tab[ks, 2, 3] = sh['closed'][ks]
        tab[ks, 3, :3] = sh['uy'][ks]
        self._write_colors(ks)
        if upload:
            self._upload_shapes(ks)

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
        # the bricks, in groups: the segments of all, then their entries (from
        # an even texel), at most _FAR after them: (bricks, first texels)
        first = np.flatnonzero(np.diff(ent_brick, prepend=-1) != 0)
        n_ent = np.append(first, n_e)
        n_seg = np.append((np.cumsum(cnt) - cnt)[first], len(segs))
        size = n_seg + 2 * n_ent
        groups = []
        start, end = 0, self._top
        while start < len(first):
            stop = np.searchsorted(size, size[start] + _FAR, 'right') - 1
            stop = max(int(stop), start + 1)
            o_seg = end
            o_ent = o_seg + int(n_seg[stop] - n_seg[start])
            o_ent += o_ent % 2
            end = o_ent + 2 * int(n_ent[stop] - n_ent[start])
            groups.append((start, stop, o_seg, o_ent))
            start = stop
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
            cell = _brick_ijk(ent_brick, n)[:, k]
            off = self._sh['o'][ent_shape, k] - (g0[k] + (cell + 0.5) * b[k])
            # (the shapes by plane, then last drawn first: a single integer
            # key, already nearly sorted, is much faster than a lexsort)
            o_k = self._sh['o'][:, k]
            ids = np.arange(len(o_k))
            rank = np.empty_like(ids)
            rank[np.lexsort((-ids, o_k))] = ids
            key = ent_brick * len(o_k) + rank[ent_shape]
            order = np.argsort(key, kind='stable')
            ent_brick, ent_shape, inside = (
                ent_brick[order],
                ent_shape[order],
                inside[order],
            )
            pos, cnt, ref, off = pos[order], cnt[order], ref[order], off[order]
        mirror = np.zeros(n_e)
        if k is None and n_e:
            # (not a stack: the normal of the plane, in their place)
            normals = np.cross(self._sh['ux'], self._sh['uy'])
            off, mirror = _octahedral(normals)[ent_shape].T
        if k is not None and n_e:
            # Mirror each coplanar run when traversing the list backwards
            # so reversing the plane order preserves the coplanar z-order.
            boundaries = (ent_brick[1:] != ent_brick[:-1]) | (
                off[1:] != off[:-1]
            )
            starts = np.flatnonzero(np.r_[True, boundaries])
            ends = np.r_[starts[1:], n_e]
            mirror = np.repeat(
                starts + ends - 1, ends - starts
            ) - 2 * np.arange(n_e)
        # the bricks of rect: their new lists (or none)
        region = _region(rect)
        self._bricks.reshape(*n[::-1], 4)[region] = (0, 0, -1e30, 1e30)
        if self._covers is not None:
            self._covers.append((out.get('cover'), region))
            if len(self._covers) > _MOST_EDITS:
                self._covers = None
        for start, stop, o_seg, o_ent in groups:
            si = slice(n_seg[start], n_seg[stop])
            ei = slice(n_ent[start], n_ent[stop])
            self._d[o_seg : o_seg + si.stop - si.start] = segs[si]
            n_g = ei.stop - ei.start
            ent = self._d[o_ent : o_ent + 2 * n_g].reshape(n_g, 2, 4)
            shape = ent_shape[ei] + 1
            ent[:, 0, 0] = np.where(inside[ei], -shape, shape)
            # (from the entry back to its segments)
            back = o_ent - o_seg + si.start
            ent[:, 0, 1] = back + 2 * np.arange(n_g) - pos[ei]
            ent[:, 0, 2] = cnt[ei]
            ent[:, 0, 3] = off[ei]
            ent[:, 1, :3] = ref[ei]
            ent[:, 1, 3] = mirror[ei]
            pair = o_ent // 2 - ei.start - MID_PAIR
            self._bricks[ent_brick[first[start:stop]], 0] = (
                first[start:stop] + pair
            )
        if n_e:
            at = ent_brick[first]
            self._bricks[at, 1] = np.diff(n_ent)
            if k is not None:
                self._bricks[at, 2] = np.minimum.reduceat(off, first)
                self._bricks[at, 3] = np.maximum.reduceat(off, first)
        if upload and end > self._top:
            self._upload(self._top, end)
        self._top = end
        return True

    def _average(self, covers):
        """Set the averages of the bricks that covers (in order; None: of
        all) are of."""
        sh = self._sh
        if covers is None:
            v3 = _aabb(sh, np.arange(len(sh['paths'])))[1]
            self._covers = covers = [
                (out.get('cover'), _region(rect))
                for out, rect in _build_all(sh, self._grid, v3)
            ]
        if self._leaves is None:
            self._leaves = np.zeros((*self._grid['n'][::-1], 7), np.float32)

        def average(cover):
            return lod.brick_averages(
                cover[0], sh['fill'], sh['edge'], sh['hw']
            )

        with ThreadPoolExecutor(_THREADS) as pool:
            for (_, region), (at, values) in zip(
                covers, pool.map(average, covers), strict=True
            ):
                self._leaves[region] = 0
                self._leaves.reshape(-1, 7)[at] = values

    def _upload_lod(self):
        texels = _rows(
            lod.pyramid(self._leaves).reshape(-1, 4), width=_TEX_WIDTH
        )
        if self._tex_lod is None:
            self._tex_lod = self._new_texture('lod', 'lod', texels)
        else:
            self._tex_lod.set_data(texels)

    def _upload_coarse(self):
        self._upload_lod()
        n = self._grid['n']
        nc = -(-n // 4)
        occ = np.zeros((nc[2] * 4, nc[1] * 4, nc[0] * 4), np.float32)
        occ[: n[2], : n[1], : n[0]] = self._bricks[:, 1].reshape(
            n[2], n[1], n[0]
        )
        occ = occ.reshape(nc[2], 4, nc[1], 4, nc[0], 4).sum((1, 3, 5))
        coarse = np.zeros((int(np.prod(nc)), 4), np.float32)
        coarse[:, 0] = occ.reshape(-1)
        coarse = _rows(coarse)
        if self._tex_coarse is None:
            self._tex_coarse = self._new_texture('coarse', 'coarse', coarse)
            self.shared_program['u_nc'] = nc.astype(np.float32)
        else:
            self._tex_coarse.set_data(coarse)

    def _try_incremental(self, sh):
        old = self._sh
        if old is None:
            return False
        # (m old shapes, and at most one new)
        m, n = len(old['paths']), len(sh['paths'])
        if n not in (m, m + 1) or n > self._cap:
            return False
        grid = self._grid
        tol = 1e-9 * float(np.max(grid['n'] * grid['b']))
        widened = sh['hw'][:m] != old['hw'][:m]
        # (moved to another plane, or a new closedness)
        moved = (
            (sh['closed'][:m] != old['closed'][:m])
            | np.any(np.abs(sh['o'][:m] - old['o'][:m]) > tol, axis=1)
            | np.any(np.abs(sh['ux'][:m] - old['ux'][:m]) > 1e-12, axis=1)
            | np.any(np.abs(sh['uy'][:m] - old['uy'][:m]) > 1e-12, axis=1)
        )
        edited = np.array(
            [sh['sources'][k] is not old['sources'][k] for k in range(m)],
            bool,
        )
        margin = grid['margin']
        if widened.any():
            margin = self._margin_left(sh, m)
            if margin is None:
                # (their lists reach too little)
                moved |= widened
                widened[:] = False
                margin = grid['margin']
        changed = np.flatnonzero(edited | moved).tolist()
        if n > m:
            changed.append(m)
        if len(changed) > max(8, n // 64):
            return False
        aabb = np.vstack([old['aabb'][:m], np.full((n - m, 6), np.nan)])
        if changed:
            aabb[changed] = _aabb(sh, changed)[0]
        sh['aabb'] = aabb
        sh['reach'] = np.append(old['reach'], sh['hw'][m:] + margin)
        # (the grid stays: strokes within the margin, shapes in the grid,
        # a stack stays one)
        if float(sh['hw'].max(initial=0.0)) * 2.0 > margin + 1e-12:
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
        reach = sh['hw'] + margin
        if changed:
            box = sh['aabb'][changed]
            r = reach[changed][:, None]
            if np.any(box[:, :3] - r < g0) or np.any(
                box[:, 3:] + r > grid['g1']
            ):
                return False
        recolor = np.flatnonzero(
            np.any(sh['fill'][:m] != old['fill'][:m], axis=1)
            | np.any(sh['edge'][:m] != old['edge'][:m], axis=1)
        )
        self._sh = sh
        if widened.any():
            grid['margin'] = margin
            self.shared_program['u_margin'] = float(margin)
            wide = np.flatnonzero(widened)
            tab = self._shape_table()
            tab[wide, 0, 3] += sh['hw'][wide] - old['hw'][wide]
            tab[wide, 1, 3] = sh['hw'][wide]
            recolor = np.union1d(recolor, wide)
        if not changed:
            if len(recolor):
                self._write_colors(recolor)
                self._upload_shapes(recolor)
                self._recolor_lod(recolor)
            self.last_edit = ('incremental', 0)
            return True
        dirty = np.union1d(changed, recolor)
        if len(recolor):
            self._recolor_lod(recolor)
        boxes = _dirty_boxes(old, sh, changed, moved, grid['margin'], tol)
        if not len(boxes):
            self._write_shapes(dirty)
            self.last_edit = ('incremental', 0)
            return True
        # the bricks around the old and new outlines
        half = 0.5 * float(np.linalg.norm(b))
        lo = np.floor((boxes[:, :3] - half - g0) / b).astype(np.int64).min(0)
        hi = np.floor((boxes[:, 3:] + half - g0) / b).astype(np.int64).max(0)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, nb - 1)
        if np.prod(hi - lo + 1) > 0.5 * np.prod(nb):
            return False  # (most of the grid: as fast rebuilt, and compact)
        out = build_bricks(
            _subset(sh, _near(sh, grid, lo, hi)), grid, (lo, hi)
        )
        self._write_shapes(dirty)
        if not self._append(out, (lo, hi)):
            return False  # (no room: rebuilt)
        sh['reach'] = np.minimum(sh['reach'], sh['hw'] + margin)
        sh['reach'][changed] = sh['hw'][changed] + margin
        self._average([(out.get('cover'), _region((lo, hi)))])
        # (the rows of the bricks of rect)
        first, last = int(_brick_index(lo, nb)), int(_brick_index(hi, nb))
        w = min(len(self._bricks), _TEX_WIDTH)
        r0, r1 = first // w, last // w + 1
        rows = _rows(self._bricks[r0 * w : r1 * w], width=w)
        self._tex_bricks.set_data(rows, offset=(r0, 0))
        self._upload_coarse()
        self.last_edit = ('incremental', int(np.prod(hi - lo + 1)))
        return True

    def _recolor_lod(self, ks):
        """The averages of the bricks around shapes ks, in new colors or
        widths: all of them, from what covers them, if the shapes are many."""
        if len(ks) > 64:
            self._average(self._covers)
            self._upload_lod()
            return
        sh, grid = self._sh, self._grid
        g0, b, n = grid['g0'], grid['b'], grid['n']
        box = sh['aabb'][ks]
        r = float(sh['hw'][ks].max()) + grid['margin']
        lo = np.floor((box[:, :3].min(0) - r - g0) / b).astype(np.int64)
        hi = np.floor((box[:, 3:].max(0) + r - g0) / b).astype(np.int64)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, n - 1)
        if 16 * np.prod(hi - lo + 1) > np.prod(n):
            self._average(self._covers)
        else:
            near = _subset(sh, _near(sh, grid, lo, hi))
            out = build_bricks(near, grid, (lo, hi))
            self._average([(out.get('cover'), _region((lo, hi)))])
        self._upload_lod()

    def _margin_left(self, sh, m):
        """The margin that the lists of the m first shapes have beyond their
        new half widths (at most as built), or None (too little)."""
        grid = self._grid
        hw, k = sh['hw'], grid['stack']
        left = float((self._sh['reach'] - hw[:m]).min())
        if k is not None and grid['n'][k] > 1 and left < grid['margin']:
            # (along a stack, the lists reach less far)
            return None
        left = min(left, grid['margin0'])
        return left if 2.0 * float(hw.max()) <= left else None

    @property
    def n_shapes(self):
        if self._sh is None:
            return 0
        n = len(self._sh['paths'])
        return n if self._dead is None else n - int(self._dead.sum())

    def _prepare_transforms(self, view) -> None:
        pass

    def draw(self):
        if not self.visible or self._sh is None:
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
        grid = self._grid
        lo, hi = grid['g0'], grid['g1']
        if self._flat_view:
            kz = 1.0 / max(hi[2] - lo[2], 1e-30)
            vis_to_fb = vis_to_fb.copy()
            vis_to_fb[:, 2] = 0
            vis_to_fb[2, :] = (0, 0, kz, -kz * (lo[2] + hi[2]) / 2)
        vis_to_render = fb_to_render @ vis_to_fb
        p = self.shared_program
        # the anchor: near the view (the center of the framebuffer, at the
        # depth of the grid), in the grid; as a brick and a fraction of it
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
        p['u_one_plane'] = self._one_plane_in_slab()
        # (no averages of a slice, as they include the shapes around it, nor
        # during a drag, as they include the dragged shapes)
        p['u_use_lod'] = _LOD and self._slab is None and self._move is None
        p['u_slab'] = self._slab is not None
        if self._slab is not None:
            s_lo, s_hi, fade = self._slab
            # (widened for rounding: shapes at its ends are in the slice)
            pad = 1e-5 * grid['b'][2]
            p['u_slab_range'] = (
                s_lo - pad - anchor[2],
                s_hi + pad - anchor[2],
            )
            p['u_fade'] = fade
        # back faces (one per pixel, the eye inside too)
        c = 0.5 * (lo + hi)
        eps = 1e-3 * float(np.max(hi - lo))
        pts = c + np.vstack([np.zeros(3), np.eye(3) * eps])
        mapped = _project(vis_to_render, pts)
        det = np.linalg.det(mapped[1:] - mapped[0])
        p['u_opacity'] = opacity
        self._sync_clipping_planes(to_anchor)
        with self.update_gl_state(
            cull_face=True,
            front_face='ccw' if det > 0 else 'cw',
            depth_func='lequal',
        ):
            super().draw()

    def _sync_clipping_planes(self, to_anchor):
        # (a new function when the number of planes changes)
        function = self._clipper.fshader['clip_with_planes']
        if function is not self._clip_function:
            self._clip_function = function
            self.shared_program.frag['clip_with_planes'] = function
        vis_to_clip = _matrix(
            self.transforms.get_transform('visual', self._clipper.coord_system)
        )
        if self._flat_view:
            vis_to_clip[:, 2] = 0  # (2D views are drawn at z = 0)
        self.shared_program['u_vis_to_clip'] = (
            vis_to_clip @ to_anchor
        ).T.astype(np.float32)

    def _one_plane_in_slab(self):
        """Whether the slab meets at most one plane of the stack (normal to
        it): then the shapes it shows are all in one plane."""
        grid, slab = self._grid, self._slab
        if slab is None or grid['stack'] != 2:
            return False
        lo, hi, _ = slab
        u = grid['planes']
        return (
            int(np.searchsorted(u, hi, 'right') - np.searchsorted(u, lo)) <= 1
        )
