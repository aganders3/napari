"""The interface QtViewer expects from a rendering canvas."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

    from qtpy.QtGui import QImage, QKeyEvent
    from qtpy.QtWidgets import QWidget

    from napari._vispy.utils.qt_font import QtFontManager
    from napari.components import ViewerModel
    from napari.layers import Layer
    from napari.utils.key_bindings import KeymapHandler


class CanvasBackend(Protocol):
    """What napari's Qt code uses from a canvas.

    ``VispyCanvas`` is the default implementation. Other backends (selected by
    the ``experimental.rendering_backend`` setting, or passed to ``QtViewer``
    as ``canvas_class``) only need to match this shape; they don't need to
    import or subclass anything from napari. See
    ``napari.utils.rendering_backend`` for how a package registers one.

    Matching the members isn't enough. The canvas must also:

    - set ``viewer.dims._play_ready = True`` after each draw, because playback
      waits for it before moving to the next frame;
    - call ``_enter_canvas`` and ``_leave_canvas`` on the parent ``QtViewer``
      when the mouse enters and leaves the native widget;
    - remove a layer's visual when ``viewer.layers.events.removed`` fires.
      ``QtViewer`` only tells the canvas about added layers.

    .. warning::

        This is experimental and not public API. Members can be added, changed
        or removed in any napari release, without a deprecation period.
    """

    layer_to_visual: dict[Layer, Any]
    """Mapping from each napari layer to the canvas's visual for it."""

    _closing: bool
    """Set by ``Viewer.close`` so the canvas stops drawing while closing."""

    def __init__(
        self,
        *,
        viewer: ViewerModel,
        parent: QWidget | None,
        font_manager: QtFontManager,
        font_family: str,
        key_map_handler: KeymapHandler,
        size: tuple[int, int],
        autoswap: bool,
        config: dict[str, Any],
    ) -> None:
        """Create the canvas; ``QtViewer`` passes these as keywords."""
        ...

    @property
    def native(self) -> QWidget:
        """The Qt widget to embed. Must have a ``resized`` signal."""
        ...

    @property
    def size(self) -> tuple[int, int]:
        """Canvas size in logical pixels, as (height, width)."""
        ...

    @size.setter
    def size(self, size: tuple[int, int]) -> None: ...

    @property
    def screen_changed(self) -> Callable[..., Any]:
        """Slot to call when the window moves to another screen."""
        ...

    def add_visual_for_layer(self, layer: Layer, /) -> Any:
        """Create the visual for ``layer``, add it to the scene and return it."""
        ...

    def dispatch_key_press(self, event: QKeyEvent, /) -> None:
        """Send a Qt key press to napari's key bindings."""
        ...

    def dispatch_key_release(self, event: QKeyEvent, /) -> None:
        """Send a Qt key release to napari's key bindings."""
        ...

    def screenshot(self) -> QImage:
        """Render and return the current view."""
        ...

    def delete(self) -> None:
        """Schedule the native widget for deletion."""
        ...
