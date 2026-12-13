"""Convert VisPy mouse events into napari's own MouseEvent."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeAlias

from napari.utils._mouse_event import Key, MouseEvent

if TYPE_CHECKING:
    import numpy as np
    from vispy.app.canvas import MouseEvent as VispyMouseEvent

    VectorF64: TypeAlias = np.ndarray[tuple[int], np.dtype[np.float64]]

# Kept for code that imports the old name.
NapariMouseEvent = MouseEvent


def _inverted(native: Any) -> bool:
    inverted = getattr(native, 'inverted', None)
    return bool(inverted()) if callable(inverted) else False


def from_vispy_event(
    event: VispyMouseEvent, nested: bool = True, **napari_fields: Any
) -> MouseEvent:
    """Make a napari MouseEvent from a VisPy one.

    ``press_event`` and ``last_event`` are converted one level deep.
    ``napari_fields`` sets the world-space fields (``position`` etc.).
    """

    def convert(other: VispyMouseEvent | None) -> MouseEvent | None:
        if other is None or not nested:
            return None
        return from_vispy_event(other, nested=False)

    return MouseEvent(
        type=event.type,
        pos=event.pos,
        button=event.button,
        buttons=tuple(event.buttons or ()),
        modifiers=tuple(Key(getattr(m, 'name', m)) for m in event.modifiers),
        delta=event.delta,
        inverted=_inverted(event.native),
        press_event=convert(event.press_event),
        last_event=convert(event.last_event),
        native=event.native,
        handled=event.handled,
        _backend_event=event,
        **napari_fields,
    )
