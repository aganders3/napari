from __future__ import annotations

import typing

import numpy as np
from superqt.utils import qdebounced

from napari._vispy.layers._shapes_bricks import ShapesBricksLayer
from napari._vispy.layers.base import VispyBaseLayer
from napari._vispy.utils.gl import BLENDING_MODES
from napari._vispy.utils.text import _has_visible_text, update_text
from napari._vispy.visuals.shapes import ShapesVisual
from napari.settings import get_settings
from napari.utils.events import disconnect_events
from napari.utils.shapes_renderer import ShapesRenderer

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
        self._bricks = ShapesBricksLayer(layer, node)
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
        renderer = get_settings().experimental.shapes_renderer
        if renderer != self._renderer:
            # (the other renderer's visuals: cleared once, when switching)
            if renderer == ShapesRenderer.mesh:
                self._bricks.clear()
            else:
                self._set_mesh_data(clear=True)
            self._renderer = renderer
        if renderer == ShapesRenderer.mesh:
            self._set_mesh_data()
        else:
            self._bricks.update()
        # Call to update order of translation values with new dims:
        self._on_matrix_change()
        self._update_text(update_node=False)
        self.node.update()

    def _set_mesh_data(self, *, clear: bool = False) -> None:
        mesh = self.layer._data_view._mesh
        has_faces = not clear and len(mesh.displayed_triangles) > 0
        if has_faces:
            # Reverse NumPy axis order for Vispy.
            vertices = mesh.vertices[:, ::-1]
            faces = mesh.displayed_triangles
            colors = mesh.displayed_triangles_colors
        else:
            vertices = np.zeros((3, self.layer._slice_input.ndisplay))
            faces = np.array([[0, 1, 2]])
            colors = np.array([[0, 0, 0, 0]])

        if (
            has_faces
            and self.layer._slice_input.ndisplay == 3
            and self.layer.ndim == 2
        ):
            vertices = np.pad(vertices, ((0, 0), (0, 1)), mode='constant')

        self.node.shape_faces.set_data(
            vertices=vertices, faces=faces, face_colors=colors
        )
        self.node.shape_faces.visible = has_faces

    def _on_visible_change(self) -> None:
        super()._on_visible_change()
        if not self.layer.visible:
            self._bricks._was_visible = False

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
