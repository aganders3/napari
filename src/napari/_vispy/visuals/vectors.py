from __future__ import annotations

from typing import TYPE_CHECKING

from vispy.scene.visuals import Compound, Mesh, ProjectedLine

from napari._vispy.visuals.clipping_planes_mixin import ClippingPlanesMixin

if TYPE_CHECKING:
    from napari._vispy.utils.qt_font import FontInfo


class VectorsVisual(ClippingPlanesMixin, Compound):
    """
    Vectors vispy visual with clipping plane functionality

    Components:
        - Mesh for the 'triangle' and 'arrow' styles (vispy.MeshVisual)
        - Lines for the 'line' style (vispy.ProjectedLineVisual)
    """

    def __init__(self, font_info: FontInfo) -> None:
        super().__init__(
            [
                Mesh(),
                # width in scene units, like the mesh
                ProjectedLine(connect='segments', scaling='scene'),
            ],
            font_info=font_info,
        )

    @property
    def mesh(self) -> Mesh:
        """Mesh for the 'triangle' and 'arrow' styles"""
        return self._subvisuals[0]

    @property
    def line(self) -> ProjectedLine:
        """Lines for the 'line' style"""
        return self._subvisuals[1]
