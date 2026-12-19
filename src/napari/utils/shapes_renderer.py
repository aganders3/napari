"""Utility module to choose how Shapes layers are rendered.

This module is intended to be used if napari settings are not used.
If `set_renderer` is used next to settings, the state of the settings
may be inconsistent with the renderer used.
"""

from enum import StrEnum


class ShapesRenderer(StrEnum):
    """How Shapes layers are rendered."""

    mesh = 'mesh'
    """Triangulate the faces and edges of the shapes and draw the meshes."""
    bricks = 'bricks'
    """Experimental: draw the shapes from their outlines on the GPU, with no
    triangulation. All the shapes go in one grid of bricks, and each pixel
    composites the shapes along its view ray in depth order: exact when
    zoomed in and for shapes in any planes (crossing or not), and in 2D
    views of nD shapes, all of them are cut to the slice."""

    def __str__(self) -> str:
        return str(self.value)

    @classmethod
    def _missing_(cls, value: object) -> 'ShapesRenderer':
        if isinstance(value, str) and value.lower() in cls.__members__:
            return cls[value.lower()]
        # (an earlier experimental renderer)
        if isinstance(value, str) and value.lower() == 'tiles':
            return cls.bricks
        raise ValueError(f"'{value}' is not a valid ShapesRenderer.")


def get_renderer() -> ShapesRenderer:
    """Get the renderer used by Shapes layers."""
    from napari.layers.shapes._shapes_models import shape

    return shape.SHAPES_RENDERER


def set_renderer(renderer: ShapesRenderer | str) -> ShapesRenderer:
    """Set the renderer used by Shapes layers.

    Existing layers switch renderer when the setting changes (see
    `Shapes._on_renderer_change`). Setting it here only affects the shapes
    created or updated afterwards.

    Returns
    -------
    ShapesRenderer
        The previous renderer.
    """
    from napari.layers.shapes._shapes_models import shape

    prev = shape.SHAPES_RENDERER
    shape.SHAPES_RENDERER = ShapesRenderer(renderer)
    return prev
