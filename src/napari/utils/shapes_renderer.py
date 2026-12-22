"""Experimental Shapes renderer selection."""

from enum import StrEnum


class ShapesRenderer(StrEnum):
    mesh = 'mesh'
    bricks = 'bricks'

    @classmethod
    def _missing_(cls, value: object):
        if isinstance(value, str):
            name = value.lower()
            return cls.bricks if name == 'tiles' else cls.__members__.get(name)
        return None


_renderer = ShapesRenderer.mesh


def get_renderer() -> ShapesRenderer:
    return _renderer


def set_renderer(renderer: ShapesRenderer | str) -> ShapesRenderer:
    """Set the renderer for new or updated shapes and return the previous one."""
    global _renderer
    previous, _renderer = _renderer, ShapesRenderer(renderer)
    return previous
