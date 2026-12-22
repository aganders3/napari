"""Prepare a Shapes layer's outlines and slice for the bricks visual."""

from __future__ import annotations

import typing

import numpy as np

from napari.layers.shapes._shapes_utils import path_plane

if typing.TYPE_CHECKING:
    from napari._vispy.visuals.shapes import ShapesVisual
    from napari.layers import Shapes

# Cache outlines within one slab thickness of the current thick slice.
_SLAB_FADE = 0.75


class ShapesBricksLayer:
    """Keep the brick data, slice window and nonplanar strokes in sync."""

    def __init__(self, layer: Shapes, node: ShapesVisual) -> None:
        self.layer = layer
        self.node = node
        self._slab_window = None
        self._edge_widths = None

    def update(self) -> None:
        """Upload outlines and update the slice.

        A thick slice starts with a padded window. After the first 3D view
        we keep all depths for the current slice of higher dimensions.
        Moving within a cached window then only changes the clipping slab.
        """
        layer = self.layer
        bricks = self.node.shape_bricks
        sl = layer._slice_input
        if layer.ndim == 2:
            self._slab_window = None
            data_view = layer._data_view
            indices = [
                i
                for i in data_view._z_order
                if len(data_view._displayed)
                and data_view._displayed[i]
                and len(data_view.shapes[i]._edge_path) > 1
            ]
            planes = (
                [(None, *self._plane_data(None, indices))] if indices else []
            )
            bricks.set_slab(None, flat_view=sl.ndisplay == 2)
            bricks.set_planes(planes)
            self._set_edge_data([])
            return
        view3 = sl.ndisplay == 3
        data_view = layer._data_view
        shapes = data_view.shapes
        order = list(sl.order)
        dims3 = (order[-3], *order[-2:])
        others = order[:-3]
        point, m_left, m_right = layer._data_slice.as_array()
        low, high = point - m_left, point + m_right
        thin = np.isclose(low, high)
        low[thin] -= 0.5
        high[thin] += 0.5
        d = dims3[0]
        key = (dims3, tuple(low[others]), tuple(high[others]))
        at = (tuple(point), tuple(m_left), tuple(m_right), view3)
        win = self._slab_window
        pad = 0.0 if thin[d] else high[d] - low[d]
        w_lo, w_hi = (
            (-np.inf, np.inf) if view3 else (low[d] - pad, high[d] + pad)
        )
        if win is not None:
            old_key, old_lo, old_hi, old_at, edges = win
            requested_lo, requested_hi = (
                (w_lo, w_hi) if view3 else (low[d], high[d])
            )
            if (
                old_key == key
                and old_lo <= requested_lo
                and requested_hi <= old_hi
            ):
                w_lo, w_hi = old_lo, old_hi
                if at != old_at:
                    self._slab_window = (key, w_lo, w_hi, at, edges)
                    self._set_view(view3, low[d], high[d], thin[d], *edges)
                    return
        stacks = {}
        paths = {}
        lines = []
        dims_rev = tuple(int(ax) for ax in dims3[::-1])
        plane_ck = ('plane', dims3)
        use_others = bool(others)
        if use_others:
            lo_o = low[others]
            hi_o = high[others]
        d0, d1, d2 = dims_rev
        for i in data_view._z_order:
            shape = shapes[i]
            box = shape._bounding_box
            if use_others and not (
                np.all(box[0, others] >= lo_o)
                and np.all(box[1, others] <= hi_o)
            ):
                continue
            if box[1, d] < w_lo or box[0, d] > w_hi:
                continue
            # (x, y, z: the depth; cached, so unchanged shapes are not
            # rebuilt)
            path = shape._outline_in(dims_rev)
            outlines = shape.__dict__['_outlines']
            if len(path) < 2:
                continue
            paths[i] = path
            if plane_ck not in outlines:
                # Fast axis-aligned plane check from the already-computed bbox
                b0, b1 = box[0], box[1]
                f0 = bool(b0[d0] == b1[d0])
                f1 = bool(b0[d1] == b1[d1])
                f2 = bool(b0[d2] == b1[d2])
                nf = f0 + f1 + f2
                if nf == 1:
                    a = 2 if f2 else (1 if f1 else 0)
                    pk = (a, float(b0[dims_rev[a]]))
                elif nf > 1:
                    a = 0 if f0 else 1
                    pk = (a, float(b0[dims_rev[a]]))
                else:
                    pk = _plane_key(path)
                outlines[plane_ck] = pk
            plane = outlines[plane_ck]
            if plane is None:
                if shape.edge_width > 0:
                    lines.append(i)
            else:
                orientation, offset = plane
                indices, offsets = stacks.setdefault(orientation, ([], []))
                indices.append(i)
                offsets.append(offset)
        planes = [
            (key, *self._plane_data(key, ks, offsets, paths))
            for key, (ks, offsets) in stacks.items()
        ]
        bricks.set_planes(planes)
        # (shapes not in a plane: their edges, cut to the slab)
        line_paths = [paths[i] for i in lines]
        self._slab_window = (key, w_lo, w_hi, at, (lines, line_paths))
        self._set_view(view3, low[d], high[d], thin[d], lines, line_paths)

    def _set_view(self, view3, low, high, thin, lines, paths):
        """Bricks, nD shapes: in 3D, all; in 2D, the slab (low, high along
        the depth), and the edges of the shapes lines (not in a plane; their
        paths, x, y, depth) cut to it."""
        shapes = self.layer._data_view.shapes
        if view3:
            self.node.shape_bricks.set_slab(None, flat_view=False)
            self._set_edge_data(lines)
            return
        fade = 0.0 if thin else _SLAB_FADE
        self.node.shape_bricks.set_slab(
            (0.0, 0.0, 1.0), low, high, fade=fade, flat_view=True
        )
        owner, xyz, connect = _clip_to_slab(
            paths,
            [shapes[i]._edge_closed for i in lines],
            [shapes[i].edge_width for i in lines],
            low,
            high,
        )
        mid = 0.5 * (low + high)
        half = 0.5 * (high - low)
        alpha = 1.0 - fade * np.abs(xyz[:, 2] - mid) / half
        lines = np.asarray(lines, dtype=int)
        self._set_edge_data(lines, (lines[owner], xyz[:, :2], alpha, connect))

    def _plane_data(self, key, indices, offsets=None, paths3=None):
        """The matrix (planes -> visual) and data of the shapes in a stack of
        parallel planes (offsets: of the plane of each shape; paths3: their
        outlines (x, y, z), default: the displayed ones)."""
        data_view = self.layer._data_view
        shapes = [data_view.shapes[i] for i in indices]
        if paths3 is None:
            sources = [s._edge_path for s in shapes]
            outlines = [path[:, ::-1] for path in sources]
        else:
            outlines = [paths3[i] for i in indices]
            sources = outlines
        z = None
        if key is None:
            # 2D: (x, y) = (column, row)
            matrix = np.eye(4)
            paths = outlines
        else:
            # (from the middle plane)
            offsets = np.asarray(offsets, dtype=float)
            base = 0.5 * (offsets.min() + offsets.max())
            z = offsets - base
            matrix = _plane_matrix((key, base))
            if isinstance(key, int):
                # Axis-aligned permutation: avoid matrix multiply & inverse
                cols = (
                    slice(1, None)
                    if key == 0
                    else slice(None, None, 2)
                    if key == 1
                    else slice(None, 2)
                )
                paths = [path[:, cols] for path in outlines]
            else:
                inv = np.linalg.inv(matrix)
                rt = inv[:3, :3].T
                tr = inv[:3, 3]
                paths = [(path @ rt + tr)[:, :2] for path in outlines]
        fill = data_view.face_color[indices]
        fill[[not s._filled for s in shapes]] = 0
        data = {
            'paths': paths,
            'closed': np.array([s._edge_closed for s in shapes], dtype=bool),
            'fill_color': fill,
            'edge_color': data_view.edge_color[indices],
            'edge_width': np.array([s.edge_width for s in shapes]),
            # (edits: only the shapes whose outline changed are rebuilt)
            'sources': sources,
            'z': z,
        }
        return matrix, data

    def _set_edge_data(self, indices, cut=None) -> None:
        """Draw the edges of the shapes that are not in a plane as lines
        (cut: their pieces, as (shape of each point, displayed (x, y), alpha,
        connect (to the next point)); default: the displayed outlines,
        opaque)."""
        data_view = self.layer._data_view
        shapes = data_view.shapes
        if cut is None:
            indices = [i for i in indices if shapes[i].edge_width > 0]
            if indices:
                paths = data_view.outlines(indices)
                lengths = [len(path) for path in paths]
                owner = np.repeat(indices, lengths)
                pos = np.concatenate(paths)[:, ::-1]
                # (each point to the next, except at the end of each path)
                connect = np.ones(len(pos), dtype=bool)
                connect[np.cumsum(lengths) - 1] = False
        else:
            owner, pos, alpha, connect = cut
        if not len(indices) or not len(owner):
            self._edge_widths = None
            self.node.shape_edges.visible = False
            return
        color = data_view.edge_color[owner]
        if cut is not None:
            color[:, 3] *= alpha
        self._edge_widths = np.asarray(data_view.edge_widths, np.float32)[
            owner
        ]
        self.node.shape_edges.set_data(
            pos=pos, color=color, connect=connect, width=self._edge_widths
        )
        self.node.shape_edges.visible = True

    def update_edge_width(self) -> None:
        # The edge widths are in scene units, but the shape edge widths are
        # in data units: scale them by the (mean) scale of the data to scene
        # transform.
        if self._edge_widths is None:
            return
        linear = self.node.transform.matrix[:3, :3]
        ndisplay = self.layer._slice_input.ndisplay
        scale = np.linalg.svd(linear[:ndisplay, :ndisplay], compute_uv=False)
        self.node.shape_edges.set_data(width=self._edge_widths * scale.mean())

    def clear(self) -> None:
        self._slab_window = None
        self.node.shape_bricks.set_planes([])
        self._set_edge_data([])


def _plane_matrix(key) -> np.ndarray:
    """4x4 matrix: plane (x, y, z = 0) -> visual, of a plane key.

    key: (axis, offset) for the plane x[axis] = offset, or (normal, offset)
    (rounded unit normal, as a tuple, and offset along it).
    """
    m = np.eye(4)
    a, offset = key
    if isinstance(a, int):
        # (the other two axes, in order, then the normal)
        axes = [k for k in range(3) if k != a] + [a]
        m[:3, :3] = np.eye(3)[:, axes]
        m[a, 3] = offset
        return m
    n = np.asarray(a, dtype=float)
    n /= np.linalg.norm(n)
    u = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    m[:3, 0], m[:3, 1], m[:3, 2] = u, v, n
    m[:3, 3] = offset * n
    return m


def _clip_to_slab(paths, closed, widths, lo, hi):
    """The pieces of outlines (x, y, z) in lo <= z <= hi: the outline of each
    point, the points (M, 3), and whether each is connected to the next.
    Pieces shorter than the width in (x, y) (crossing the slab nearly
    edge-on) are stretched to it, so that they show as dots."""
    if not paths:
        return np.zeros(0, int), np.zeros((0, 3)), np.zeros(0, bool)
    paths = [
        np.concatenate([p, p[:1]]) if c and len(p) > 2 else p
        for p, c in zip(paths, closed, strict=True)
    ]
    lengths = np.array([len(p) - 1 for p in paths])
    seg = np.repeat(np.arange(len(paths)), lengths)
    pts = np.concatenate(paths).astype(float)
    # (the segments: from each point to the next, but not across paths)
    last = np.cumsum(lengths + 1) - 1
    first = np.delete(np.arange(len(pts) - 1), last[:-1])
    a, b = pts[first], pts[first + 1]
    dz = b[:, 2] - a[:, 2]
    flat = dz == 0
    with np.errstate(divide='ignore', invalid='ignore'):
        ta = (lo - a[:, 2]) / dz
        tb = (hi - a[:, 2]) / dz
    inside = (lo <= a[:, 2]) & (a[:, 2] <= hi)
    t0 = np.where(flat, np.where(inside, 0.0, 1.0), np.minimum(ta, tb))
    t1 = np.where(flat, np.where(inside, 1.0, 0.0), np.maximum(ta, tb))
    t0, t1 = np.maximum(t0, 0.0), np.minimum(t1, 1.0)
    keep = np.flatnonzero(t0 <= t1)
    if not len(keep):
        return np.zeros(0, int), np.zeros((0, 3)), np.zeros(0, bool)
    a, b, t0, t1, seg = a[keep], b[keep], t0[keep], t1[keep], seg[keep]
    p = a + t0[:, None] * (b - a)
    q = a + t1[:, None] * (b - a)
    # (a segment continues the piece of the previous one if it is the next
    # one, of the same outline, and they meet in the slab)
    cont = np.zeros(len(keep), dtype=bool)
    cont[1:] = (
        (np.diff(keep) == 1)
        & (seg[1:] == seg[:-1])
        & (t1[:-1] == 1.0)
        & (t0[1:] == 0.0)
    )
    ends = np.ones(len(keep), dtype=bool)
    ends[:-1] = ~cont[1:]
    # pieces of one segment shorter than the width: dots
    ab = q[:, :2] - p[:, :2]
    length = np.hypot(ab[:, 0], ab[:, 1])
    width = np.asarray(widths, dtype=float)[seg]
    dot = ~cont & ends & (length < width)
    if dot.any():
        d = np.where(
            length[dot, None] > 0,
            ab[dot] / np.maximum(length[dot, None], 1e-300),
            [1.0, 0.0],
        )
        c = 0.5 * (p[dot] + q[dot])
        h = 0.5 * width[dot, None] * d
        p[dot] = np.column_stack([c[:, :2] - h, c[:, 2]])
        q[dot] = np.column_stack([c[:, :2] + h, c[:, 2]])
    # the points: the start of each piece, then the end of each segment
    starts = np.flatnonzero(~cont)
    at = np.arange(len(keep)) + np.cumsum(~cont)
    out = np.empty((len(keep) + len(starts), 3))
    out[at] = q
    out[at[starts] - 1] = p[starts]
    owner = np.empty(len(out), dtype=int)
    owner[at] = seg
    owner[at[starts] - 1] = seg[starts]
    connect = np.ones(len(out), dtype=bool)
    connect[at[ends]] = False
    return owner, out, connect


def _plane_key(path):
    """Return an outline's plane as (orientation, offset), if planar."""
    path = np.asarray(path, dtype=float)
    flat = np.flatnonzero(np.ptp(path, axis=0) == 0)
    if len(flat) == 1 or (len(flat) > 1 and len(path) > 1):
        a = int(flat[-1] if len(flat) == 1 else flat[0])
        return (a, float(path[0, a]))
    plane = path_plane(path)
    if plane is None:
        return None
    point, normal = plane
    # one orientation for the normals of a plane
    k = np.argmax(np.abs(normal))
    normal = normal * np.sign(normal[k])
    normal = tuple(np.round(normal, 6))
    return (normal, round(float(np.dot(point, normal)), 6))
