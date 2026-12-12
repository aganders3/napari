"""The backend-neutral CameraController must match VisPy's own gestures.

Each test replays the same mouse input twice from the same starting camera:
once through the VisPy canvas backend (today's behaviour) and once through
:class:`~napari.components._camera_controller.CameraController`, then
compares the resulting camera models.
"""

import numpy as np
import pytest
from vispy.util import keys

from napari.components._camera_controller import (
    CameraController,
    angles_to_arcball_quat,
    arcball_quat_to_angles,
)

DRAG = [(250, 200), (262, 191), (301, 152), (322, 171), (318, 163)]
WHEEL_POS = (120, 300)
ORIENTATIONS = [
    ('towards', 'down', 'right'),
    ('away', 'up', 'right'),
    ('towards', 'up', 'left'),
    ('away', 'down', 'left'),
]
SHIFT = (keys.SHIFT,)


class _Harness:
    def __init__(self, viewer):
        self.viewer = viewer
        self.camera = viewer.scene.camera
        self.canvas = viewer.window._qt_viewer.canvas
        self.canvas.size = (400, 500)
        self.backend = self.canvas._scene_canvas._backend

    @property
    def view_size(self):
        return tuple(self.canvas.view.rect.size)

    def sync(self):
        self.canvas.camera.on_draw(None)

    def prepare(self, ndisplay, orientation, perspective=0):
        self.viewer.dims.ndisplay = ndisplay
        self.camera.orientation = orientation
        self.camera.center = (9, 7, 11)
        self.camera.zoom = 3
        if ndisplay == 3:
            self.camera.angles = (10, -25, 40)
            self.camera.perspective = perspective
        self.sync()

    # --- input through VisPy ---------------------------------------------
    def vispy_drag(self, button, mods=()):
        be = self.backend
        be._vispy_mouse_press(
            pos=DRAG[0], button=button, buttons=[button], modifiers=mods
        )
        for p in DRAG[1:]:
            be._last_time = 0  # defeat VisPy's 10 ms move throttle
            be._vispy_mouse_move(pos=p, buttons=[button], modifiers=mods)
        be._vispy_mouse_release(pos=DRAG[-1], button=button, modifiers=mods)

    def vispy_wheel(self):
        self.canvas._scene_canvas.events.mouse_wheel(
            pos=WHEEL_POS, delta=(0, 2), modifiers=()
        )

    # --- the same input through the controller ---------------------------
    def controller_drag(self, button, mods=()):
        ctrl = CameraController(self.camera, self.viewer.dims)
        size = self.view_size
        ctrl.mouse_press(DRAG[0], button, mods, view_size=size)
        for p in DRAG[1:]:
            ctrl.mouse_move(p, {button}, mods, view_size=size)
        ctrl.mouse_release(DRAG[-1], button, mods, view_size=size)

    def controller_wheel(self):
        ctrl = CameraController(self.camera, self.viewer.dims)
        ctrl.mouse_wheel(WHEEL_POS, (0, 2), view_size=self.view_size)

    def assert_same(self, vispy_input, controller_input):
        self.sync()
        start = self.camera.model_dump()
        vispy_input()
        self.sync()
        expected = self.camera.model_dump()
        assert expected != start, 'the gesture should change the camera'
        expected_dirs = (self.camera.view_direction, self.camera.up_direction)

        self.camera.update(start)
        self.sync()
        controller_input()
        got = self.camera.model_dump()

        n = self.viewer.dims.ndisplay
        # In 2D the controller leaves the non-displayed center value alone,
        # whereas syncing back from VisPy resets it to 0.
        np.testing.assert_allclose(
            got['center'][-n:], expected['center'][-n:], rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(got['zoom'], expected['zoom'], rtol=1e-6)
        np.testing.assert_allclose(got['perspective'], expected['perspective'])
        if n == 3:
            # compare rotations, not Euler triples, which are not unique
            np.testing.assert_allclose(
                (self.camera.view_direction, self.camera.up_direction),
                expected_dirs,
                atol=1e-6,
            )


@pytest.fixture
def harness(make_napari_viewer, _disable_throttling):
    viewer = make_napari_viewer()
    viewer.add_image(np.zeros((20, 30, 40)))
    return _Harness(viewer)


@pytest.mark.parametrize('orientation', ORIENTATIONS)
@pytest.mark.parametrize('button', [1, 2], ids=['pan', 'zoom'])
def test_2d_drag_matches_vispy(harness, orientation, button):
    harness.prepare(2, orientation)
    harness.assert_same(
        lambda: harness.vispy_drag(button),
        lambda: harness.controller_drag(button),
    )


@pytest.mark.parametrize('orientation', ORIENTATIONS)
@pytest.mark.parametrize('ndisplay', [2, 3])
def test_wheel_matches_vispy(harness, orientation, ndisplay):
    harness.prepare(ndisplay, orientation)
    harness.assert_same(harness.vispy_wheel, harness.controller_wheel)


@pytest.mark.parametrize('orientation', ORIENTATIONS)
@pytest.mark.parametrize('perspective', [0, 30])
@pytest.mark.parametrize(
    ('button', 'mods'),
    [(1, ()), (2, ()), (1, SHIFT), (2, SHIFT)],
    ids=['rotate', 'zoom', 'pan', 'fov'],
)
def test_3d_drag_matches_vispy(
    harness, orientation, perspective, button, mods
):
    harness.prepare(3, orientation, perspective)
    harness.assert_same(
        lambda: harness.vispy_drag(button, mods),
        lambda: harness.controller_drag(button, mods),
    )


@pytest.mark.parametrize('orientation', ORIENTATIONS)
def test_arcball_quat_matches_vispy_helpers(orientation):
    from vispy.util.quaternion import Quaternion

    from napari._vispy.camera import (
        napari_angles_to_vispy_quat,
        vispy_quat_to_napari_angles,
    )

    angles = (10, -25, 40)
    q = napari_angles_to_vispy_quat(angles, orientation)
    np.testing.assert_allclose(
        angles_to_arcball_quat(angles, orientation),
        [q.w, q.x, q.y, q.z],
        atol=1e-12,
    )
    q2 = Quaternion(0.3, -0.5, 0.7, 0.4)
    np.testing.assert_allclose(
        arcball_quat_to_angles(
            np.array([q2.w, q2.x, q2.y, q2.z]), orientation
        ),
        vispy_quat_to_napari_angles(q2, orientation),
    )
