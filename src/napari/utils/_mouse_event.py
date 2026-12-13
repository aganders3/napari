"""napari's own mouse event type.

Mouse callbacks receive a :class:`MouseEvent`. Its attribute names follow
the VisPy event they replace (``pos``, ``button``, ``buttons``,
``modifiers``, ``delta``, ``press_event``, ``last_event``, ``native``,
``handled``) so existing callbacks keep working, plus napari's own
world-space fields. The set of fields is kept close to what a canvas
library such as rendercanvas or the browser provides, so a backend other
than VisPy can fill it in.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

__all__ = ['Key', 'MouseEvent']


class Key(str):
    """A key name such as ``'Shift'``.

    A ``str``, so ``'Shift' in event.modifiers`` works, and it compares
    equal to VisPy's key constants (``vispy.util.keys.SHIFT``).
    """

    __slots__ = ()

    @property
    def name(self) -> str:
        """The key name, as on VisPy's ``Key``."""
        return str(self)


@dataclass(eq=False)
class MouseEvent:
    """A mouse event delivered to napari mouse callbacks.

    Attributes
    ----------
    type : str
        ``'mouse_press'``, ``'mouse_move'``, ``'mouse_release'``,
        ``'mouse_double_click'`` or ``'mouse_wheel'``.
    pos : np.ndarray
        Position in canvas logical pixels, ``(x, y)`` from the top left.
    button : int or None
        The button that changed: 1 left, 2 right, 3 middle.
    buttons : tuple of int
        The buttons held down.
    modifiers : tuple of Key
        The modifier keys held down, e.g. ``('Shift',)``.
    delta : np.ndarray
        Wheel scroll ``(dx, dy)`` in steps; zero for other events.
    inverted : bool
        Whether the wheel delta is inverted ("natural" scrolling).
    press_event : MouseEvent or None
        The press that started the current drag, if any.
    last_event : MouseEvent or None
        The previous event in the current drag, if any.
    native : object
        The toolkit's own event (a Qt event in the Qt app), if any.
    handled : bool
        Set to True by a callback to stop further handling, e.g. by the
        camera.
    position : np.ndarray
        The mouse position in world coordinates.
    view_direction : np.ndarray or None
        The camera view direction in world coordinates (3D only).
    up_direction : np.ndarray or None
        The camera up direction in world coordinates.
    camera_zoom : float
        The camera zoom.
    dims_displayed : list of int
        The displayed dimensions.
    dims_point : list of float
        The current ``viewer.dims.point``, unrelated to the mouse position.
    viewbox : tuple of int
        Grid coordinates of the view under the mouse.
    """

    type: str
    pos: np.ndarray
    button: int | None = None
    buttons: tuple[int, ...] = ()
    modifiers: tuple[Key, ...] = ()
    delta: Any = (0.0, 0.0)
    inverted: bool = False
    press_event: MouseEvent | None = None
    last_event: MouseEvent | None = None
    native: Any = None
    handled: bool = False
    position: Any = ()
    view_direction: Any = None
    up_direction: Any = None
    camera_zoom: float = 1.0
    dims_displayed: list[int] = field(default_factory=list)
    dims_point: list[float] = field(default_factory=list)
    viewbox: tuple[int, int] = (0, 0)
    # The backend event this was made from. Unknown attributes are looked
    # up on it, with a deprecation warning, for compatibility.
    _backend_event: Any = field(default=None, repr=False)

    @property
    def is_dragging(self) -> bool:
        """Whether a button was pressed and is still held."""
        return self.press_event is not None

    def __getattr__(self, name: str) -> Any:
        # Only called for attributes the dataclass does not define.
        backend_event = self.__dict__.get('_backend_event')
        if name.startswith('_') or backend_event is None:
            raise AttributeError(name)
        value = getattr(backend_event, name)
        warnings.warn(
            f'MouseEvent.{name} comes from the VisPy event and is '
            'deprecated since napari 0.7.0; it will be removed in 0.8.0.',
            FutureWarning,
            stacklevel=2,
        )
        return value
