"""Convert VisPy mouse events into napari's own MouseEvent."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, TypeAlias

from napari.utils._mouse_event import Key, MouseEvent

if TYPE_CHECKING:
    import numpy as np
    from vispy.app.canvas import MouseEvent as VispyMouseEvent

    VectorF64: TypeAlias = np.ndarray[tuple[int], np.dtype[np.float64]]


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


class NapariMouseEvent(MouseEvent):
    """Deprecated: build a MouseEvent with the old constructor signature.

    napari used to subclass VisPy's MouseEvent here and construct it as
    ``NapariMouseEvent(event=..., view_direction=..., ...)``. Downstream
    code (napari-plot) does the same, so this keeps that call working, with
    a warning, and returns an ordinary napari MouseEvent.
    """

    def __init__(
        self,
        event: VispyMouseEvent,
        view_direction: VectorF64 | None,
        up_direction: VectorF64 | None,
        camera_zoom: float,
        position: VectorF64,
        dims_displayed: list[int],
        dims_point: list[float],
        viewbox: tuple[int, int],
    ) -> None:
        warnings.warn(
            'NapariMouseEvent is deprecated since napari 0.7.0 and will be '
            'removed in 0.8.0; use napari._vispy.mouse_event.from_vispy_event.',
            FutureWarning,
            stacklevel=2,
        )
        converted = from_vispy_event(
            event,
            view_direction=view_direction,
            up_direction=up_direction,
            camera_zoom=camera_zoom,
            position=position,
            dims_displayed=dims_displayed,
            dims_point=dims_point,
            viewbox=viewbox,
        )
        self.__dict__.update(converted.__dict__)
