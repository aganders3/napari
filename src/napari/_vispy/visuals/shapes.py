from __future__ import annotations

from typing import TYPE_CHECKING

from vispy.scene.visuals import Compound, Markers, Mesh, ProjectedLine

from napari._vispy.visuals.clipping_planes_mixin import ClippingPlanesMixin
from napari._vispy.visuals.shapes_bricks import ShapesBricksVisual
from napari._vispy.visuals.shapes_tiles import ShapesTilesVisual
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
        - Faces and edges of the shapes in planes (ShapesTilesVisual), with
          the 'tiles' renderer (and 'bricks' in 2D)
        - Faces and edges of the shapes in 3D, in any planes
          (ShapesBricksVisual), with the 'bricks' renderer
        - Lines for the edges of the other shapes, e.g. not planar in 3D
          (vispy.ProjectedLineVisual), with the 'tiles' renderer
        - Lines for highlights of shape outlines (vispy.ProjectedLineVisual)
        - Lines for highlights (vispy.ProjectedLineVisual)
        - Vertices for highlights (vispy.MarkersVisual)
        - Text labels (vispy.TextVisual)
    """

    def __init__(self, font_info: FontInfo) -> None:
        self._shape_faces = Mesh()
        self._shape_tiles = ShapesTilesVisual()
        self._shape_bricks = ShapesBricksVisual()
        # edge width in scene units, like the shapes
        self._shape_edges = ProjectedLine(scaling='scene')
        self._shape_highlights = ProjectedLine()
        self._highlight_lines = ProjectedLine()
        self._highlight_vertices = Markers()
        self._text = Text(font_info=font_info)
        super().__init__(
            [
                self._shape_faces,
                self._shape_tiles,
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
    def shape_tiles(self) -> ShapesTilesVisual:
        """Faces and edges of the shapes in planes ('tiles' renderer)"""
        return self._shape_tiles

    @property
    def shape_bricks(self) -> ShapesBricksVisual:
        """Faces and edges of the shapes in 3D, in any planes ('bricks'
        renderer)"""
        return self._shape_bricks

    @property
    def shape_edges(self) -> ProjectedLine:
        """Lines for the edges of the shapes that are not in a plane
        ('tiles' renderer)"""
        return self._shape_edges

    @property
    def shape_highlights(self) -> ProjectedLine:
        """Lines for highlights of shape outlines"""
        return self._shape_highlights

    @property
    def highlight_lines(self) -> ProjectedLine:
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
