"""Averages of bricks, and of blocks of them: what a pixel larger than a
brick (or a brick with too many shapes) shows.

A tree over the 3D grid: each node covers LOD_FACTOR**3 nodes of the level
below (level 0: the bricks), and has an average color, and its opacity seen
along x, y and z: how much of the light along each axis its shapes stop. A
flat layer is a grid one brick deep, so its tree is one over an image.
"""

from __future__ import annotations

import numpy as np

LOD_FACTOR = 4
_S = 8  # samples across a brick: a mask of 8 x 8 bits for each shape in it
_ALL = np.uint64(0xFFFFFFFFFFFFFFFF)
_ROW = np.uint64(0xFF)
# (bits of a row at or after q, and before it: q in 0..8)
_AFTER = np.array([(0xFF << q) & 0xFF for q in range(_S + 1)], np.uint64)
_BEFORE = _AFTER ^ _ROW
_ROWS_AFTER = np.array(
    [sum(0xFF << 8 * j for j in range(q, _S)) for q in range(_S + 1)],
    np.uint64,
)
_ROWS_BEFORE = _ROWS_AFTER ^ _ALL
_MOST = 1 << 16  # shapes of a brick to composite, at most


def _covered(masks):
    """The part (0..1) of the samples in each mask."""
    if hasattr(np, 'bitwise_count'):
        count = np.bitwise_count(masks)
    else:  # (numpy < 2)
        bits = np.unpackbits(np.ascontiguousarray(masks).view(np.uint8))
        count = bits.reshape(-1, 64).sum(1)
    return count / np.float32(64)


def _first_sample(x):
    """The first of the samples (of a brick -0.5..0.5) after x."""
    return np.clip(np.ceil((x + 0.5) * _S - 0.5), 0, _S).astype(np.int64)


def _masks(a, b, ref, inside, first, cnt):
    """Which samples of its brick each shape covers (even-odd, as in the
    fragment shader: from the reference point, up or down, then across).

    a, b: ends of the segments; ref: of each entry (all in the face of the
    brick, -0.5..0.5); first, cnt: the segments of each entry."""
    ent = np.repeat(np.arange(len(cnt)), cnt)
    flips = np.zeros(len(a), np.uint64)
    xr, yr = ref[ent, 0], ref[ent, 1]
    (ax, ay), (bx, by) = a.T, b.T
    for j in range(_S):
        y = (j + 0.5) / _S - 0.5
        i = np.flatnonzero((ay > y) != (by > y))
        x = ax[i] + (y - ay[i]) * (bx[i] - ax[i]) / (by[i] - ay[i])
        q = _first_sample(x)
        bits = np.where(x > xr[i], _AFTER[q], _BEFORE[q])
        flips[i] ^= bits << np.uint64(8 * j)
    i = np.flatnonzero((ax > xr) != (bx > xr))
    y = ay[i] + (xr[i] - ax[i]) * (by[i] - ay[i]) / (bx[i] - ax[i])
    q = _first_sample(y)
    flips[i] ^= np.where(y > yr[i], _ROWS_AFTER[q], _ROWS_BEFORE[q])
    mask = np.where(inside, _ALL, np.uint64(0))
    some = cnt > 0
    if some.any():
        mask[some] ^= np.bitwise_xor.reduceat(flips, first[some])
    return mask


def _lengths(a, b, grow):
    """The part (0..1) of each segment within the brick grown by grow."""
    t0, t1 = np.zeros(len(a), a.dtype), np.ones(len(a), a.dtype)
    d = b - a
    with np.errstate(divide='ignore', invalid='ignore'):
        for ax in range(a.shape[1]):
            half = 0.5 + grow[:, ax]
            # (parallel: both are infinite, of one sign if it is outside)
            ta = (-half - a[:, ax]) / d[:, ax]
            tb = (half - a[:, ax]) / d[:, ax]
            t0 = np.fmax(t0, np.fmin(ta, tb))
            t1 = np.fmin(t1, np.fmax(ta, tb))
    return np.maximum(t1 - t0, 0)


def coverage(shapes, grid, out, local):
    """What each shape covers of each brick, from their lists (out: see
    build_bricks; local: the row in shapes of each entry): all of the averages
    but the colors and widths (see brick_averages). None: no lists."""
    segs = out['segs']
    brick, ids, inside, first, cnt, ref3 = out['ent']
    if not len(brick):
        return None
    b = grid['b'].astype(np.float32)
    ux, uy = (shapes[k][local].astype(np.float32) for k in ('ux', 'uy'))
    nrm = np.abs(np.cross(ux, uy))
    hw = shapes['hw'][local].astype(np.float32)
    ref = (ref3 / b).astype(np.float32)
    n_e = len(brick)
    ent = np.repeat(np.arange(n_e), cnt)
    # the face of the brick that each plane is seen best through
    dom = np.argmax(nrm, axis=1) if grid['stack'] is None else None
    mask = np.zeros(n_e, np.uint64)
    line = np.zeros(n_e, np.float32)
    for k in range(3) if dom is not None else (grid['stack'],):
        es = np.flatnonzero(dom == k) if dom is not None else np.arange(n_e)
        if not len(es):
            continue
        o2 = [i for i in range(3) if i != k]
        use = [*o2, k] if dom is not None else o2
        if dom is None:
            sg, of, se = segs, first, ent
        else:
            sel = np.flatnonzero(dom[ent] == k)
            sg, se = segs[sel], ent[sel]
            of = np.cumsum(cnt[es]) - cnt[es]
        ends = [
            np.column_stack(
                [
                    ref[se, i]
                    + (sg[:, j] * ux[se, i] + sg[:, j + 1] * uy[se, i]) / b[i]
                    for i in use
                ]
            )
            for j in (0, 2)
        ]
        filled = _masks(
            ends[0][:, :2],
            ends[1][:, :2],
            ref[es][:, o2],
            inside[es],
            of,
            cnt[es],
        )
        # (only where the plane is in the brick)
        if dom is None:
            within = np.abs(ref[:, k]) <= 0.5
            filled[~within] = 0
        else:
            within = np.ones(len(es), bool)
            n3 = np.cross(ux[es], uy[es]) * b
            s = (np.arange(_S) + 0.5) / _S - 0.5
            x, y = np.tile(s, _S), np.repeat(s, _S)
            at = ref[es]
            z = (
                at[:, k, None]
                - (
                    n3[:, o2[0], None] * (x - at[:, o2[0], None])
                    + n3[:, o2[1], None] * (y - at[:, o2[1], None])
                )
                / n3[:, k, None]
            )
            filled &= np.packbits(
                np.abs(z) <= 0.5, axis=1, bitorder='little'
            ).view(np.uint64)[:, 0]
        mask[es] = np.where(shapes['closed'][local[es]], filled, np.uint64(0))
        # strokes: their length in the brick (grown by the stroke) x width
        grow = hw[se, None] / b[use]
        if dom is not None:
            grow[:, 2] = 0
        part = _lengths(*ends, grow) * np.hypot(
            sg[:, 2] - sg[:, 0], sg[:, 3] - sg[:, 1]
        )
        length = np.bincount(se, part, minlength=n_e)[es] * within
        area = np.prod(b[o2] + 2 * hw[es, None], axis=1)
        line[es] = 2 * length * nrm[es, k] / area
    # composited in order: the top of each plane first
    k = grid['stack']
    if k is None:
        n_s = len(shapes['hw'])
        order = np.argsort(brick * n_s + n_s - 1 - local, kind='stable')
    else:
        order = np.arange(n_e)  # (as they are listed)
    start = np.flatnonzero(np.diff(brick, prepend=-1) != 0)
    count = np.diff(np.append(start, n_e))
    longest = np.argsort(-count, kind='stable')
    start, count = start[longest], count[longest]
    # (opacity along the other axes, for each plane's along its own)
    if dom is None:
        slope = np.broadcast_to(np.eye(3, dtype=np.float32)[k], (n_e, 3))
        round_ = np.float32(2 / np.pi) * b / b[k]
        round_[k] = 1.0
        round_ = np.broadcast_to(round_, (n_e, 3))
    else:
        rows = np.arange(n_e)
        slope = nrm / nrm[rows, dom][:, None] * b / b[dom][:, None]
        round_ = np.float32(2 / np.pi) * b / b[dom][:, None]
        round_[rows, dom] = 1.0
    return {
        'brick': brick[start],
        'start': start.astype(np.int32),
        'count': count.astype(np.int32),
        'order': order.astype(np.int32),
        'shape': ids.astype(np.int32),
        'mask': mask,
        'line': line,
        'slope': slope,
        'round': round_,
    }


def brick_averages(cover, fill, edge, hw):
    """(bricks, their averages: (n, 7): color x weight, weight, opacity along
    x, y, z), from what covers them and the colors and half widths of all the
    shapes."""
    if cover is None:
        return np.zeros(0, np.int64), np.zeros((0, 7), np.float32)
    start, count, order = cover['start'], cover['count'], cover['order']
    shape, mask = cover['shape'], cover['mask']
    slope, round_ = cover['slope'], cover['round']
    line = np.minimum(cover['line'] * hw[shape].astype(np.float32), 1.0)
    n_b = len(start)
    seen = np.zeros(n_b, np.uint64)  # the samples covered so far
    n_seen = np.zeros(n_b, np.float32)  # (how much of the brick they are)
    res = np.zeros((n_b, 7), np.float32)
    total = res[:, 3]  # opacity (a view)
    stop = np.searchsorted(-count, -np.arange(min(count[0], _MOST)), 'left')
    for r, m in enumerate(stop):
        es = order[start[:m] + r]
        # the stroke, anywhere; the fill, less the half of it on the fill
        s = shape[es]
        f, e = fill[s], edge[s]
        w_edge = line[es] * e[:, 3] * (1.0 - total[:m])
        now = mask[es]
        new = _covered(now & ~seen[:m])
        both = _covered(now & seen[:m])
        clear = 1.0 - total[:m] / np.maximum(n_seen[:m], total[:m] + 1e-9)
        w_fill = f[:, 3] * (new + both * clear)
        w_fill *= 1.0 - 0.5 * line[es] / np.maximum(
            new + both, 0.5 * line[es] + 1e-9
        )
        w_fill = np.minimum(w_fill, 1.0 - total[:m] - w_edge)
        res[:m, :3] += w_fill[:, None] * f[:, :3] + w_edge[:, None] * e[:, :3]
        res[:m, 4:] += (
            w_fill[:, None] * slope[es] + w_edge[:, None] * round_[es]
        )
        total[:m] += w_fill + w_edge
        seen[:m] |= now
        n_seen[:m] = _covered(seen[:m])
    np.minimum(res[:, 4:], 1.0, out=res[:, 4:])
    return cover['brick'], res


def _pool(v, how, axis=0):
    """v (z, y, x, ...) reduced along one axis, LOD_FACTOR at a time."""
    if v.shape[axis] == 1:
        return v  # (a flat layer: much faster)
    return how.reduceat(v, np.arange(0, v.shape[axis], LOD_FACTOR), axis=axis)


def _mean(v, axis, widths, wider):
    """The means of v along one axis, LOD_FACTOR at a time, weighted by the
    widths of the nodes (wider: of the nodes they are pooled in)."""
    shape = [1] * v.ndim
    shape[axis] = -1
    total = _pool(v * widths[axis].reshape(shape), np.add, axis)
    return total / wider[axis].reshape(shape)


def pyramid(leaves):
    """All the levels of the tree, one after the other, from the averages of
    the bricks (z, y, x, 7): (n, 2, 4) texels: color, -; opacities, -."""
    levels = []
    v = leaves
    # how many bricks wide the nodes are, along each axis (fewer at the end)
    widths = [np.ones(s, np.float32) for s in v.shape[:3]]
    while True:
        tex = np.zeros((*v.shape[:3], 2, 4), np.float32)
        tex[..., 0, :3] = v[..., :3] / np.maximum(v[..., 3:4], 1e-12)
        tex[..., 1, :3] = v[..., 4:]
        levels.append(tex.reshape(-1, 2, 4))
        if max(v.shape[:3]) == 1:
            return np.concatenate(levels)
        wider = [_pool(w, np.add) for w in widths]
        color = v[..., :4]
        for axis in range(3):
            color = _mean(color, axis, widths, wider)
        up = np.empty((*color.shape[:3], 7), np.float32)
        up[..., :4] = color
        for axis in range(3):
            # through the nodes along the axis; the mean across it
            clear = 1.0 - v[..., 6 - axis]
            clear = _pool(clear, np.multiply, axis)
            for other in {0, 1, 2} - {axis}:
                clear = _mean(clear, other, widths, wider)
            up[..., 6 - axis] = 1.0 - clear
        v, widths = up, wider
