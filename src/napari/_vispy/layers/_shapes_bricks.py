"""Prepare a Shapes layer's outlines and slice for the bricks visual."""

from __future__ import annotations

import typing
from functools import partial

import numpy as np

from napari.layers.shapes._shapes_utils import (
    outline_segments,
    path_plane,
    triangulate_edge,
)

if typing.TYPE_CHECKING:
    from napari._vispy.visuals.shapes import ShapesVisual
    from napari.layers import Shapes

# Cache outlines within one slab thickness of the current thick slice.
_SLAB_FADE = 0.75


class _SlabWindow(typing.NamedTuple):
    """What the bricks hold: the shapes within lo..hi along the depth."""

    key: tuple  # (displayed dims, slice of the others)
    lo: float
    hi: float
    at: tuple | None  # (the slab last shown; None: a 3D view)
    lines: list[int]  # shapes not in a plane
    paths: list[np.ndarray]  # their outlines


class ShapesBricksLayer:
    """Keep the brick data, slice window and nonplanar strokes in sync."""

    def __init__(self, layer: Shapes, node: ShapesVisual) -> None:
        self.layer = layer
        self.node = node
        self._slab_window: _SlabWindow | None = None

    def update(self) -> None:
        """Upload outlines and update the slice.

        A thick slice starts with a padded window. After the first 3D view
        we keep all depths for the current slice of higher dimensions.
        Moving within a cached window then only changes the clipping slab.
        """
        layer = self.layer
        if layer.ndim == 2:
            self._update_2d()
            return
        view3 = layer._slice_input.ndisplay == 3
        data_view = layer._data_view
        shapes = data_view.shapes
        order = list(layer._slice_input.order)
        dims3 = tuple(order[-3:])
        others = order[:-3]
        point, m_left, m_right = layer._data_slice.as_array()
        low, high = point - m_left, point + m_right
        thin = np.isclose(low, high)
        low[thin] -= 0.5
        high[thin] += 0.5
        d = dims3[0]
        key = (dims3, tuple(low[others]), tuple(high[others]))
        # (only the depth: the slice is NaN along displayed dims, and NaN
        # never compares equal)
        at = None if view3 else (low[d], high[d], bool(thin[d]))
        requested = (-np.inf, np.inf) if view3 else (low[d], high[d])
        win = self._slab_window
        if (
            win is not None
            and win.key == key
            and win.lo <= requested[0]
            and requested[1] <= win.hi
        ):
            w_lo, w_hi = win.lo, win.hi
            if at != win.at:
                self._slab_window = win._replace(at=at)
                self._set_view(
                    view3, low[d], high[d], thin[d], win.lines, win.paths
                )
                return
        else:
            pad = 0.0 if view3 or thin[d] else high[d] - low[d]
            w_lo, w_hi = requested[0] - pad, requested[1] + pad
        boxes = np.array([s._bounding_box for s in shapes]).reshape(
            len(shapes), 2, layer.ndim
        )
        in_window = (
            np.all(boxes[:, 0, others] >= low[others], axis=1)
            & np.all(boxes[:, 1, others] <= high[others], axis=1)
            & (boxes[:, 1, d] >= w_lo)
            & (boxes[:, 0, d] <= w_hi)
        )
        z_order = data_view._z_order
        stacks = {}
        paths = {}
        lines = []
        dims_rev = dims3[::-1]
        # (most shapes are flat along an axis: found all at once)
        lo, hi = boxes[:, 0, dims_rev], boxes[:, 1, dims_rev]
        flat = lo == hi
        is_flat = flat.any(axis=1)
        flat_axis = flat.argmax(axis=1)
        for i in z_order[in_window[z_order]]:
            shape = shapes[i]
            # (x, y, z: the depth; cached, so unchanged shapes are not
            # rebuilt)
            path = shape._outline_in(dims_rev)
            if len(path) < 2:
                continue
            paths[i] = path
            if is_flat[i]:
                axis = int(flat_axis[i])
                plane = (axis, float(lo[i, axis]))
            else:
                plane = shape._cached(
                    ('plane', dims_rev), partial(_plane_key, path)
                )
            if plane is None:
                if shape.edge_width > 0:
                    lines.append(i)
            else:
                orientation, offset = plane
                indices, offsets = stacks.setdefault(orientation, ([], []))
                indices.append(i)
                offsets.append(offset)
        self.node.shape_bricks.set_planes(
            [
                self._plane_data(orientation, indices, offsets, paths)
                for orientation, (indices, offsets) in stacks.items()
            ]
        )
        # (shapes not in a plane: their edges, cut to the slab)
        line_paths = [paths[i] for i in lines]
        self._slab_window = _SlabWindow(key, w_lo, w_hi, at, lines, line_paths)
        self._set_view(view3, low[d], high[d], thin[d], lines, line_paths)

    def _update_2d(self) -> None:
        """Upload the displayed outlines of a 2D layer."""
        self._slab_window = None
        data_view = self.layer._data_view
        indices = [
            i
            for i in data_view._z_order
            if len(data_view._displayed)
            and data_view._displayed[i]
            and len(data_view.shapes[i]._edge_path) > 1
        ]
        bricks = self.node.shape_bricks
        bricks.set_slab(None, flat_view=self.layer._slice_input.ndisplay == 2)
        bricks.set_planes([self._plane_data(None, indices)] if indices else [])
        self.node.shape_edges.visible = False

    def _set_view(self, view3, low, high, thin, lines, paths):
        """Bricks, nD shapes: in 3D, all; in 2D, the slab (low, high along
        the depth), and the edges of the shapes lines (not in a plane; their
        paths, x, y, depth) cut to it."""
        shapes = self.layer._data_view.shapes
        if view3:
            self.node.shape_bricks.set_slab(None, flat_view=False)
            dims3 = tuple(self.layer._slice_input.order[-3:])
            self._set_edge_meshes(
                (
                    path,
                    i,
                    # (slow for 3D paths: cached until the shape changes)
                    shapes[i]._cached(
                        ('edge_mesh', dims3),
                        partial(
                            triangulate_edge, path, closed=shapes[i]._closed
                        ),
                    ),
                    None,
                )
                for path, i in zip(paths, lines, strict=True)
            )
            return
        fade = 0.0 if thin else _SLAB_FADE
        self.node.shape_bricks.set_slab((low, high), fade=fade, flat_view=True)
        owner, xyz, connect = _clip_to_slab(
            paths,
            [shapes[i]._closed for i in lines],
            [shapes[i].edge_width for i in lines],
            low,
            high,
        )
        mid = 0.5 * (low + high)
        half = 0.5 * (high - low)
        alpha = 1.0 - fade * np.abs(xyz[:, 2] - mid) / half
        ends = np.flatnonzero(~connect) + 1
        self._set_edge_meshes(
            (
                xyz[start:end, :2],
                lines[owner[start]],
                triangulate_edge(xyz[start:end, :2], closed=False),
                None if thin else alpha[start:end],
            )
            for start, end in zip(np.r_[0, ends][:-1], ends, strict=True)
        )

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
            'closed': np.array([s._closed for s in shapes], dtype=bool),
            'fill_color': fill,
            'edge_color': data_view.edge_color[indices],
            'edge_width': np.array([s.edge_width for s in shapes]),
            # (edits: only the shapes whose outline changed are rebuilt)
            'sources': sources,
            'z': z,
        }
        return matrix, data

    def _set_edge_meshes(self, paths) -> None:
        """Draw nonplanar outlines or the 2D pieces cut from them: (path,
        shape index, triangulated edge, opacity along the path or None)."""
        data_view = self.layer._data_view
        vertices, faces, colors = [], [], []
        offset = 0
        for path, index, (centers, offsets, triangles), alpha in paths:
            if not len(triangles):
                continue
            width = data_view.shapes[index].edge_width
            # The 3D triangulator returns unit-radius tube offsets.
            if path.shape[1] == 3:
                width *= 0.5
            vertices.append(centers + width * offsets)
            faces.append(triangles + offset)
            rgba = np.tile(data_view.edge_color[index], (len(centers), 1))
            if alpha is not None:
                # A join can duplicate a path vertex in the mesh. Give all
                # copies its slice opacity.
                points = np.concatenate([path.astype(centers.dtype), centers])
                _, inverse = np.unique(points, axis=0, return_inverse=True)
                path_ids, center_ids = np.split(inverse.ravel(), [len(path)])
                opacity = np.zeros(len(points))
                np.maximum.at(opacity, path_ids, alpha)
                rgba[:, 3] *= opacity[center_ids]
            colors.append(rgba)
            offset += len(centers)
        visual = self.node.shape_edges
        visual.visible = bool(faces)
        if faces:
            visual.set_data(
                vertices=np.concatenate(vertices),
                faces=np.concatenate(faces),
                vertex_colors=np.concatenate(colors),
            )

    def clear(self) -> None:
        self._slab_window = None
        self.node.shape_bricks.set_planes([])
        self.node.shape_edges.visible = False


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
    segments = [
        outline_segments(p, c) for p, c in zip(paths, closed, strict=True)
    ]
    seg = np.repeat(np.arange(len(paths)), [len(a) for a, _ in segments])
    a, b = (np.concatenate(p) for p in zip(*segments, strict=True))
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
    if len(flat):
        a = int(flat[0])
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
