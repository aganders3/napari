import numpy as np
import pytest
from vispy.app.canvas import MouseEvent as VispyMouseEvent
from vispy.util import keys

from napari._vispy.mouse_event import from_vispy_event
from napari.utils._mouse_event import Key, MouseEvent


def test_key_compatible_with_strings_and_vispy_keys():
    shift = Key('Shift')
    assert shift == 'Shift'
    assert shift.name == 'Shift'
    modifiers = (shift, Key('Control'))
    # the patterns plugins use today
    assert 'Shift' in modifiers
    assert keys.SHIFT in modifiers
    assert keys.ALT not in modifiers
    assert shift == keys.SHIFT
    assert keys.CONTROL in set(modifiers)
    assert [m.name.lower() for m in modifiers] == ['shift', 'control']


class _WheelEvent:
    def __init__(self, inverted):
        self._inverted = inverted

    def inverted(self):
        return self._inverted


def test_from_vispy_event():
    press = VispyMouseEvent(
        type='mouse_press', pos=(1, 2), button=1, buttons=[1], modifiers=()
    )
    move = VispyMouseEvent(
        type='mouse_move',
        pos=(5, 6),
        buttons=[1],
        modifiers=(keys.SHIFT,),
        press_event=press,
        last_event=press,
        native=_WheelEvent(True),
    )
    event = from_vispy_event(move, position=(3.0, 4.0), camera_zoom=2.0)
    assert isinstance(event, MouseEvent)
    assert event.type == 'mouse_move'
    np.testing.assert_array_equal(event.pos, (5, 6))
    assert event.buttons == (1,)
    assert event.modifiers == ('Shift',)
    assert all(isinstance(m, Key) for m in event.modifiers)
    assert event.inverted
    assert event.is_dragging
    assert event.press_event.type == 'mouse_press'
    np.testing.assert_array_equal(event.press_event.pos, (1, 2))
    assert event.press_event.press_event is None  # converted one level deep
    assert event.position == (3.0, 4.0)
    assert event.camera_zoom == 2.0
    assert not event.handled


def test_unknown_attributes_fall_back_to_vispy_with_warning():
    vispy_event = VispyMouseEvent(type='mouse_move', pos=(0, 0))
    event = from_vispy_event(vispy_event)
    with pytest.warns(FutureWarning, match='MouseEvent.trail'):
        trail = event.trail()
    np.testing.assert_array_equal(trail, vispy_event.trail())
    with pytest.raises(AttributeError):
        _ = event.not_an_attribute


def test_unknown_attribute_without_backend_event():
    event = MouseEvent(type='mouse_move', pos=np.zeros(2))
    with pytest.raises(AttributeError):
        _ = event.source
    assert not event.is_dragging


def test_deprecated_napari_mouse_event_constructor():
    """The old constructor keeps working, with a warning, for napari-plot."""
    from napari._vispy.mouse_event import NapariMouseEvent

    vispy_event = VispyMouseEvent(type='mouse_press', pos=(1, 2), button=1)
    with pytest.warns(FutureWarning, match='NapariMouseEvent'):
        event = NapariMouseEvent(
            event=vispy_event,
            view_direction=None,
            up_direction=None,
            camera_zoom=2.0,
            position=(3.0, 4.0),
            dims_displayed=[0, 1],
            dims_point=[0.0, 0.0],
            viewbox=(0, 0),
        )
    assert isinstance(event, MouseEvent)
    assert event.button == 1
    assert event.position == (3.0, 4.0)
    assert event.camera_zoom == 2.0
