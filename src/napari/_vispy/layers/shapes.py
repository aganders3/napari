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
        if get_renderer() != ShapesRenderer.mesh:
            self._clear_mesh_data()
            self._set_tile_data()
        else:
            self._clear_tile_data()
            self._set_mesh_data()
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

    def _set_tile_data(self) -> None:
        """Draw the shapes from their outlines ('tiles' or 'bricks'
        renderer)."""
        if get_renderer() == ShapesRenderer.bricks:
            self.node.shape_tiles.set_planes([])
            self._set_brick_data()
            return
        self.node.shape_bricks.set_planes([])
        planes, lines = self._displayed_planes()
        self.node.shape_tiles.set_planes(planes)
        self._set_edge_data(lines)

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
        """Draw the shapes in bricks: in 3D, the displayed shapes; in 2D
        (nD shapes), all those in the slice of the other dims, in 3D (the last
        dim not displayed is the depth), cut to the slab of the slice."""
        layer = self.layer
        bricks = self.node.shape_bricks
        sl = layer._slice_input
        if sl.ndisplay == 3 or layer.ndim == 2:
            planes, lines = self._displayed_planes()
            bricks.set_slab(None, flat_view=sl.ndisplay == 2)
            bricks.set_planes(planes)
            self._set_edge_data(lines)
            return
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
        indices = []
        paths = {}
        for i in data_view._z_order:
            shape = shapes[i]
            box = shape._bounding_box
            if others and not (
                np.all(box[0, others] >= low[others])
                and np.all(box[1, others] <= high[others])
            ):
                continue
            # (x, y, z: the depth; cached, so unchanged shapes are not
            # rebuilt)
            path = shape._outline_in(dims3[::-1])
            if len(path) < 2:
                continue
            indices.append(i)
            paths[i] = path
        stacks, lines = _group_by_plane(data_view, indices, paths)
        planes = [
            (key, *self._plane_data(key, ks, offsets, paths))
            for key, (ks, offsets) in stacks.items()
        ]
        d = dims3[0]
        bricks.set_slab(
            (0.0, 0.0, 1.0),
            low[d],
            high[d],
            fade=0.0 if thin[d] else _SLAB_FADE,
            flat_view=True,
        )
        bricks.set_planes(planes)
        # (shapes not in a plane: as before, the ones in the slice)
        displayed = data_view._displayed
        self._set_edge_data(
            [i for i in lines if len(displayed) and displayed[i]]
        )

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
            inv = np.linalg.inv(matrix)
            paths = [
                (path @ inv[:3, :3].T + inv[:3, 3])[:, :2] for path in outlines
            ]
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

    def _set_edge_data(self, indices) -> None:
        """Draw the edges of the shapes that are not in a plane as lines."""
        data_view = self.layer._data_view
        indices = [i for i in indices if data_view.shapes[i].edge_width > 0]
        if not indices:
            self._edge_widths = None
            self.node.shape_edges.visible = False
            return
        paths = data_view.outlines(indices)
        lengths = np.array([len(path) for path in paths])
        pos = np.concatenate(paths)[:, ::-1]
        # connect each point to the next, except at the end of each path
        connect = np.ones(len(pos), dtype=bool)
        connect[np.cumsum(lengths) - 1] = False
        color = np.repeat(data_view.edge_color[indices], lengths, axis=0)
        self._edge_widths = np.repeat(
            [data_view.shapes[i].edge_width for i in indices], lengths
        ).astype(np.float32)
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

    def _clear_tile_data(self) -> None:
        self.node.shape_tiles.set_planes([])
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

    key: None (z = 0), or (axis, offset) for the plane x[axis] = offset, or
    (normal, offset) (rounded unit normal, as a tuple, and offset along it).
    """
    m = np.eye(4)
    if key is None:
        return m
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


def _group_by_plane(data_view, indices, paths3=None):
    """Group the (3D displayed) shapes by the orientation of their plane:
    stacks of parallel planes (drawn together). paths3: their outlines (x, y,
    z), by index (default: the displayed ones).

    Returns {orientation: (shape indices (in z order), offset of the plane of
    each)} (an axis or a normal and offsets as in _plane_matrix) and the
    shapes that are not in a plane (drawn as lines).
    """
    stacks: dict = {}
    lines = []
    for i in indices:
        # (x, y, z)
        path = np.asarray(
            data_view.shapes[i]._edge_path[:, ::-1]
            if paths3 is None
            else paths3[i],
            dtype=float,
        )
        flat = np.flatnonzero(np.ptp(path, axis=0) == 0)
        if len(flat) == 1 or (len(flat) > 1 and len(path) > 1):
            a = int(flat[-1] if len(flat) == 1 else flat[0])
            key = (a, float(path[0, a]))
        else:
            plane = path_plane(path)
            if plane is None:
                lines.append(i)
                continue
            point, normal = plane
            # one orientation for the normals of a plane
            k = np.argmax(np.abs(normal))
            normal = normal * np.sign(normal[k])
            normal = tuple(np.round(normal, 6))
            key = (normal, round(float(np.dot(point, normal)), 6))
        ks, offsets = stacks.setdefault(key[0], ([], []))
        ks.append(i)
        offsets.append(key[1])
    return stacks, lines
