from __future__ import annotations

import typing

import numpy as np
from superqt.utils import qdebounced

from napari._vispy.layers.base import VispyBaseLayer
from napari._vispy.utils.gl import BLENDING_MODES
from napari._vispy.utils.text import _has_visible_text, update_text
from napari._vispy.visuals.shapes import ShapesVisual
from napari.layers.shapes._shapes_models.shape import path_plane
from napari.settings import get_settings
from napari.utils.events import disconnect_events
from napari.utils.shapes_renderer import ShapesRenderer, get_renderer

# (bricks, a 2D view of nD shapes: the opacity at the ends of a thick slice)
# (bricks, 2D views of nD shapes: the shapes within this many times the
# slab's thickness of it (a thin slab: none), along the depth, so that moving
# it by as much rebuilds nothing)
_SLAB_PAD = 1.0
_SLAB_FADE = 0.75

if typing.TYPE_CHECKING:
    from napari._vispy.utils.qt_font import FontInfo
    from napari._vispy.visuals.text import Text
    from napari.layers import Shapes


class VispyShapesLayer(VispyBaseLayer):
    node: ShapesVisual
    layer: Shapes

    def __init__(self, layer: Shapes, font_info: FontInfo) -> None:
        node = ShapesVisual(font_info=font_info)
        self._renderer = None  # (the one drawing the shapes)
        # (bricks: the range of the depth whose shapes are drawn, and the
        # slice of the other dims it is for)
        self._slab_window = None
        super().__init__(layer, node, font_info=font_info)

        self._on_highlight_change_debounc = qdebounced(
            self._on_highlight_change_impl
        )

        self.layer.events.edge_width.connect(self._on_data_change)
        self.layer.events.edge_color.connect(self._on_data_change)
        self.layer.events.face_color.connect(self._on_data_change)
        self.layer.events.highlight.connect(self._on_highlight_change)
        self.layer.text.events.connect(self._on_text_change)

        # TODO: move to overlays
        self.node.highlight_vertices.symbol = 'square'
        self.node.highlight_vertices.scaling = False

        self.reset()
        self._on_data_change()

    def _on_data_change(self) -> None:
        renderer = get_renderer()
        if renderer != self._renderer:
            # (the other renderer's visuals: cleared once, when switching)
            if renderer == ShapesRenderer.mesh:
                self._clear_brick_data()
            else:
                self._clear_mesh_data()
            self._renderer = renderer
        if renderer == ShapesRenderer.mesh:
            self._set_mesh_data()
        else:
            self._set_brick_data()
        # Call to update order of translation values with new dims:
        self._on_matrix_change()
        self._update_text(update_node=False)
        self.node.update()

    def _set_mesh_data(self) -> None:
        """Draw the shapes' meshes ('mesh' renderer)."""
        faces = self.layer._data_view._mesh.displayed_triangles
        colors = self.layer._data_view._mesh.displayed_triangles_colors
        vertices = self.layer._data_view._mesh.vertices

        has_faces = (
            vertices is not None and len(vertices) > 0 and len(faces) > 0
        )

        # Note that the indices of the vertices need to be reversed to
        # go from numpy style to xyz
        if vertices is not None:
            vertices = vertices[:, ::-1]

        if not has_faces:
            vertices = np.zeros((3, self.layer._slice_input.ndisplay))
            faces = np.array([[0, 1, 2]])
            colors = np.array([[0, 0, 0, 0]])

        if (
            self.layer.nshapes
            and self.layer._slice_input.ndisplay == 3
            and self.layer.ndim == 2
        ):
            vertices = np.pad(vertices, ((0, 0), (0, 1)), mode='constant')

        self.node.shape_faces.set_data(
            vertices=vertices, faces=faces, face_colors=colors
        )
        self.node.shape_faces.visible = has_faces

    def _clear_mesh_data(self) -> None:
        self.node.shape_faces.set_data(
            vertices=np.zeros((3, self.layer._slice_input.ndisplay)),
            faces=np.array([[0, 1, 2]]),
            face_colors=np.array([[0, 0, 0, 0]]),
        )
        self.node.shape_faces.visible = False

    def _displayed_planes(self):
        """The planes of the displayed shapes (as for set_planes), and the
        shapes that are not in a plane."""
        data_view = self.layer._data_view
        displayed = data_view._displayed
        shapes = data_view.shapes
        # (bottom first)
        indices = [
            i
            for i in data_view._z_order
            if len(displayed)
            and displayed[i]
            and len(shapes[i]._edge_path) > 1
        ]
        flat = (
            self.layer._slice_input.ndisplay == 2
            or self.layer.ndim == 2
            or not indices
            or shapes[indices[0]]._edge_path.shape[1] == 2
        )
        if flat:
            stacks = {None: (indices, None)} if indices else {}
            lines = []
        else:
            stacks, lines = _group_by_plane(data_view, indices)
        planes = [
            (key, *self._plane_data(key, ks, offsets))
            for key, (ks, offsets) in stacks.items()
        ]
        return planes, lines

    def _set_brick_data(self) -> None:
        """Draw the shapes in bricks: 2D shapes as they are; nD shapes, those
        in the slice of the other dims, in 3D (in a 2D view, the last dim not
        displayed is the depth, and they are cut to the slab of the slice).

        The same bricks draw 2D and 3D views: in a 2D view, at first only the
        shapes near the slab (see _SLAB_PAD); once all of them have been
        (in a 3D view), those, as long as the slice of the other dims stays.
        Then moving the slice (or its thickness, or the view) moves the slab:
        nothing is rebuilt."""
        layer = self.layer
        bricks = self.node.shape_bricks
        sl = layer._slice_input
        if layer.ndim == 2:
            self._slab_window = None
            planes, lines = self._displayed_planes()
            bricks.set_slab(None, flat_view=sl.ndisplay == 2)
            bricks.set_planes(planes)
            self._set_edge_data(lines)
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
        # the shapes within the window around the slab (moved past it: a new
        # window around it; in 3D, or once built for 3D: all of them)
        d = dims3[0]
        key = (dims3, tuple(low[others]), tuple(high[others]))
        at = (tuple(point), tuple(m_left), tuple(m_right), view3)
        win = self._slab_window
        whole = view3 or (
            win is not None and win[0] == key and win[1] == -np.inf
        )
        if whole:
            if win is None or win[0] != key or win[1] != -np.inf:
                win = (key, -np.inf, np.inf, at, None)
        elif (
            win is None or win[0] != key or low[d] < win[1] or high[d] > win[2]
        ):
            pad = 0.0 if thin[d] else _SLAB_PAD * (high[d] - low[d])
            win = (key, low[d] - pad, high[d] + pad, at, None)
        if win is self._slab_window and win[3] != at and win[4] is not None:
            # (only the slice or the view changed, within the window: only
            # the slab, and the edges cut to it)
            self._slab_window = (*win[:3], at, win[4])
            self._set_view(view3, low[d], high[d], thin[d], *win[4])
            return
        indices = []
        paths = {}
        keys = {}
        dims_rev = tuple(int(ax) for ax in dims3[::-1])
        plane_ck = ('plane', dims3)
        use_others = bool(others)
        if use_others:
            lo_o = low[others]
            hi_o = high[others]
        w_lo, w_hi = win[1], win[2]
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
            indices.append(i)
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
            keys[i] = outlines[plane_ck]
        stacks, lines = _group_by_plane(data_view, indices, keys)
        planes = [
            (key, *self._plane_data(key, ks, offsets, paths))
            for key, (ks, offsets) in stacks.items()
        ]
        bricks.set_planes(planes)
        # (shapes not in a plane: their edges, cut to the slab)
        lines = [i for i in lines if shapes[i].edge_width > 0]
        line_paths = [paths[i] for i in lines]
        self._slab_window = (key, win[1], win[2], at, (lines, line_paths))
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
            outlines = [s._edge_path[:, ::-1] for s in shapes]
            sources = [s._edge_path for s in shapes]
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

    def _on_matrix_change(self) -> None:
        super()._on_matrix_change()
        # The edge widths are in scene units, but the shape edge widths are
        # in data units: scale them by the (mean) scale of the data to scene
        # transform.
        if getattr(self, '_edge_widths', None) is None:
            return
        linear = self.node.transform.matrix[:3, :3]
        ndisplay = self.layer._slice_input.ndisplay
        scale = np.linalg.svd(linear[:ndisplay, :ndisplay], compute_uv=False)
        self.node.shape_edges.set_data(width=self._edge_widths * scale.mean())

    def _clear_brick_data(self) -> None:
        self.node.shape_bricks.set_planes([])
        self._set_edge_data([])

    def _on_highlight_change(self) -> None:
        if len(self.layer.selected_data) > 1000:
            # Defer to next frame to avoid blocking UI
            self._on_highlight_change_debounc()
        else:
            self._on_highlight_change_impl()

    def _on_highlight_change_impl(self) -> None:
        settings = get_settings()
        self.layer._highlight_width = (
            settings.appearance.highlight.highlight_thickness
        )
        self.layer._highlight_color = (
            settings.appearance.highlight.highlight_color  # pyrefly: ignore [bad-assignment]
        )

        # Outlines of the selected and hovered shapes
        paths = self.layer._outline_shapes()
        has_outline = bool(paths)
        if has_outline:
            lengths = np.array([len(p) for p in paths])
            connect = np.ones(int(lengths.sum()), dtype=bool)
            connect[np.cumsum(lengths) - 1] = False
            self.node.shape_highlights.set_data(
                pos=np.concatenate(paths),
                connect=connect,
                color=self.layer._highlight_color,
                width=self.layer._highlight_width,
            )
        self.node.shape_highlights.visible = has_outline

        # Compute the location and properties of the vertices and box that
        # need to get rendered
        (
            vertices,
            face_color,
            edge_color,
            pos,
            _,
        ) = self.layer._compute_vertices_and_box()

        width = settings.appearance.highlight.highlight_thickness

        has_vertices = vertices is not None and len(vertices) > 0

        if not has_vertices:
            vertices = np.zeros((1, self.layer._slice_input.ndisplay))
            size = 0
        else:
            size = self.layer._vertex_size

        self.node.highlight_vertices.set_data(
            vertices,
            size=size,
            face_color=face_color,
            edge_color=edge_color,
            edge_width=width,
        )
        self.node.highlight_vertices.visible = has_vertices

        has_box = pos is not None and len(pos) > 0

        if not has_box:
            pos = np.zeros((1, self.layer._slice_input.ndisplay))
            width = 0

        self.node.highlight_lines.set_data(
            pos=pos, color=edge_color, width=width
        )
        self.node.highlight_lines.visible = has_box

    def _on_font_size_change(self):
        # this reroute needs to exist cause the base class uses
        # _on_font_size_change as well to connect to the settings
        self._update_text()

    def _update_text(self, *, update_node=True) -> None:
        """Function to update the text node properties

        Parameters
        ----------
        update_node : bool
            If true, update the node after setting the properties
        """
        text_node = self._get_text_node()
        update_text(
            node=text_node,
            layer=self.layer,
            default_font_size=self._default_font_size,
        )
        text_node.visible = _has_visible_text(self.layer)
        if update_node:
            self.node.update()

    def _get_text_node(self) -> Text:
        """Function to get the text node from the Compound visual"""
        return self.node.text

    def _on_text_change(self, event=None) -> None:
        if event is not None:
            if event.type == 'blending':
                self._on_blending_change(event)  # pyrefly: ignore [bad-argument-count]
                return
            if event.type == 'values':
                return
        self._update_text()

    def _on_blending_change(self) -> None:  # pyrefly: ignore [bad-override]
        """Function to set the blending mode"""
        shapes_blending_kwargs = BLENDING_MODES[self.layer.blending]
        self.node.set_gl_state(**shapes_blending_kwargs)

        text_node = self._get_text_node()
        text_blending_kwargs = BLENDING_MODES[self.layer.text.blending]
        text_node.set_gl_state(**text_blending_kwargs)
        self.node.update()

    def reset(self) -> None:
        super().reset()
        self._on_highlight_change()
        self._on_blending_change()

    def close(self) -> None:
        """Vispy visual is closing."""
        disconnect_events(self.layer.text.events, self)
        super().close()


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


def _reversed_plane(shape):
    """fit for _plane_key: the (cached) plane of a shape's displayed outline,
    in reversed axes."""

    def fit(_path):
        plane = shape._plane()
        return None if plane is None else (plane[0][::-1], plane[1][::-1])

    return fit


def _plane_key(path, fit=path_plane):
    """The plane of an outline (x, y, z), as (orientation, offset) (see
    _group_by_plane), or None if it is not in one. fit: path -> (point,
    normal) or None (for planes not along an axis)."""
    path = np.asarray(path, dtype=float)
    flat = np.flatnonzero(np.ptp(path, axis=0) == 0)
    if len(flat) == 1 or (len(flat) > 1 and len(path) > 1):
        a = int(flat[-1] if len(flat) == 1 else flat[0])
        return (a, float(path[0, a]))
    plane = fit(path)
    if plane is None:
        return None
    point, normal = plane
    # one orientation for the normals of a plane
    k = np.argmax(np.abs(normal))
    normal = normal * np.sign(normal[k])
    normal = tuple(np.round(normal, 6))
    return (normal, round(float(np.dot(point, normal)), 6))


def _group_by_plane(data_view, indices, keys=None):
    """Group the (3D displayed) shapes by the orientation of their plane:
    stacks of parallel planes (drawn together). keys: their planes (as from
    _plane_key), by index (default: of the displayed outlines).

    Returns {orientation: (shape indices (in z order), offset of the plane of
    each)} (an axis or a normal and offsets as in _plane_matrix) and the
    shapes that are not in a plane (drawn as lines).
    """
    stacks: dict = {}
    lines = []
    for i in indices:
        if keys is not None:
            key = keys[i]
        else:
            # (x, y, z: the plane of the shape, cached, reversed)
            shape = data_view.shapes[i]
            key = _plane_key(shape._edge_path[:, ::-1], _reversed_plane(shape))
        if key is None:
            lines.append(i)
            continue
        ks, offsets = stacks.setdefault(key[0], ([], []))
        ks.append(i)
        offsets.append(key[1])
    return stacks, lines
