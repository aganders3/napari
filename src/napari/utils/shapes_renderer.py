"""Experimental Shapes renderer selection."""

from enum import StrEnum


class ShapesRenderer(StrEnum):
    mesh = 'mesh'
    bricks = 'bricks'

    @classmethod
    def _missing_(cls, value: object):
        if isinstance(value, str):
            return cls.__members__.get(value.lower())
        return None
