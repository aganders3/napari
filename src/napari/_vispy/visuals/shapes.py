from __future__ import annotations

from typing import TYPE_CHECKING

from vispy.scene.visuals import Compound, Line, Markers, Mesh

from napari._vispy.visuals.clipping_planes_mixin import ClippingPlanesMixin
from napari._vispy.visuals.shapes_bricks import ShapesBricksVisual
from napari._vispy.visuals.text import Text

if TYPE_CHECKING:
    from napari._vispy.utils.qt_font import FontInfo


class ShapesVisual(ClippingPlanesMixin, Compound):
    """
    Compound vispy visual for shapes visualization with
    clipping planes functionality

    Components:
        - Mesh for shape faces and edges (vispy.MeshVisual), with the
          'mesh' renderer
        - Faces and edges of the shapes in planes (ShapesBricksVisual),
          with the 'bricks' renderer
        - Edge meshes for nonplanar shapes with the 'bricks' renderer
        - Lines for highlights and the interaction box
        - Vertices for highlights (vispy.MarkersVisual)
        - Text labels (vispy.TextVisual)
    """

    def __init__(self, font_info: FontInfo) -> None:
        self._shape_faces = Mesh()
        self._shape_bricks = ShapesBricksVisual()
        self._shape_edges = Mesh()
        self._shape_highlights = Line(antialias=True)
        self._highlight_lines = Line(antialias=True)
        self._highlight_vertices = Markers()
        self._text = Text(font_info=font_info)
        super().__init__(
            [
                self._shape_faces,
                self._shape_bricks,
                self._shape_edges,
                self._shape_highlights,
                self._highlight_lines,
                self._highlight_vertices,
                self._text,
            ],
            font_info=font_info,
        )

    @property
    def shape_faces(self) -> Mesh:
        """Mesh for shape faces and edges ('mesh' renderer)"""
        return self._shape_faces

    @property
    def shape_bricks(self) -> ShapesBricksVisual:
        """Faces and edges of the shapes in planes ('bricks' renderer)"""
        return self._shape_bricks

    @property
    def shape_edges(self) -> Mesh:
        """Meshes for the edges of shapes that are not in a plane
        ('bricks' renderer)"""
        return self._shape_edges

    @property
    def shape_highlights(self) -> Line:
        """Lines for highlights of shape outlines"""
        return self._shape_highlights

    @property
    def highlight_lines(self) -> Line:
        """Lines for shape highlights"""
        return self._highlight_lines

    @property
    def highlight_vertices(self) -> Markers:
        """Vertices for shape highlights"""
        return self._highlight_vertices

    @property
    def text(self) -> Text:
        """Text labels"""
        return self._text
