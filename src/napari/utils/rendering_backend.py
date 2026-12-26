"""Discovery of rendering backends provided by other packages.

.. warning::

    This is experimental. The entry point group and the ``CanvasBackend``
    protocol are not public API: they can change or be removed in any napari
    release, without a deprecation period. Packages that provide a backend
    should pin the napari versions they have been tested with.

napari draws with vispy by default. Another package can provide a different
canvas by registering a class in the ``napari.rendering_backend`` entry point
group, for example in its ``pyproject.toml``::

    [project.entry-points."napari.rendering_backend"]
    mybackend = "my_package.canvas:MyCanvas"

The class must match ``napari._qt._canvas_backend.CanvasBackend``. It doesn't
need to subclass anything from napari.

The entry point's name is the value users choose in the
``experimental.rendering_backend`` setting. Names are case-insensitive, and
``vispy`` is reserved for the built-in backend. Installing a backend
doesn't make napari run its code: listing backends only reads package metadata,
and only the chosen backend is imported, when a viewer is created.

If a backend is missing or can't be imported, napari warns and uses vispy. An
error raised while creating the canvas isn't caught. If that stops napari from
starting, override the setting with the environment variable
``NAPARI_EXPERIMENTAL_RENDERING_BACKEND=vispy``.
"""

from __future__ import annotations

import warnings
from importlib.metadata import entry_points
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from importlib.metadata import EntryPoint

    from napari._qt._canvas_backend import CanvasBackend

ENTRY_POINT_GROUP = 'napari.rendering_backend'
DEFAULT_BACKEND = 'vispy'


def _find_entry_points(name: str) -> list[EntryPoint]:
    return [
        ep
        for ep in entry_points(group=ENTRY_POINT_GROUP)
        if ep.name.lower() == name.lower()
    ]


def available_backends() -> list[str]:
    """Return the names of the installed backends, starting with the default."""
    names = {ep.name.lower() for ep in entry_points(group=ENTRY_POINT_GROUP)}
    return [DEFAULT_BACKEND, *sorted(names - {DEFAULT_BACKEND})]


def load_canvas_class(name: str) -> type[CanvasBackend] | None:
    """Import the canvas class another package registered as ``name``.

    Returns None, with a warning, if there is no such backend or it can't be
    imported.
    """
    found = _find_entry_points(name)
    if not found:
        warnings.warn(
            f'The {name!r} rendering backend is not installed. '
            f'Using {DEFAULT_BACKEND}.',
            stacklevel=2,
        )
        return None

    entry_point = found[0]
    if len(found) > 1:
        warnings.warn(
            f'More than one package provides the {name!r} rendering backend: '
            f'{", ".join(ep.value for ep in found)}. '
            f'Using {entry_point.value}.',
            stacklevel=2,
        )
    try:
        return entry_point.load()
    except Exception as e:  # noqa: BLE001
        # Third-party code: a broken backend shouldn't stop napari starting.
        warnings.warn(
            f'The {name!r} rendering backend ({entry_point.value}) could not '
            f'be loaded: {e!r}. Using {DEFAULT_BACKEND}.',
            stacklevel=2,
        )
        return None
