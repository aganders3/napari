import numpy as np
import pytest

from napari.components import Camera, Dims
from napari.components._camera_controller import (
    CameraController,
    angles_to_arcball_quat,
    arcball_quat_to_angles,
)

SIZE = (400, 300)  # (width, height)
ORIENTATIONS = [
    ('towards', 'down', 'right'),
    ('away', 'up', 'right'),
    ('towards', 'up', 'left'),
    ('away', 'down', 'left'),
]


def make(ndisplay=2, orientation=ORIENTATIONS[0], **camera_kwargs):
    dims = Dims(ndim=3, ndisplay=ndisplay)
    camera = Camera(
        center=(5, 7, 11), zoom=2, orientation=orientation, **camera_kwargs
    )
    return camera, CameraController(camera, dims)


def world_2d(ctrl, pos):
    return ctrl._gestures[2]._view_to_world(
        np.asarray(pos, float), np.asarray(SIZE, float)
    )


def drag(ctrl, points, button, mods=()):
    ctrl.mouse_press(points[0], button, mods, view_size=SIZE)
    for p in points[1:]:
        ctrl.mouse_move(p, {button}, mods, view_size=SIZE)
    ctrl.mouse_release(points[-1], button, mods, view_size=SIZE)


@pytest.mark.parametrize('orientation', ORIENTATIONS)
def test_2d_pan_keeps_grabbed_point_under_cursor(orientation):
    camera, ctrl = make(orientation=orientation)
    grabbed = world_2d(ctrl, (100, 80))
    drag(ctrl, [(100, 80), (130, 60), (170, 95)], button=1)
    np.testing.assert_allclose(world_2d(ctrl, (170, 95)), grabbed)
    assert camera.zoom == 2
    assert camera.center[0] == 5  # non-displayed value untouched


@pytest.mark.parametrize('orientation', ORIENTATIONS)
def test_2d_wheel_zooms_about_cursor(orientation):
    camera, ctrl = make(orientation=orientation)
    anchor = world_2d(ctrl, (50, 250))
    assert ctrl.mouse_wheel((50, 250), (0, 1), view_size=SIZE)
    assert camera.zoom > 2
    np.testing.assert_allclose(world_2d(ctrl, (50, 250)), anchor)


def test_2d_right_drag_zooms_about_press_point():
    camera, ctrl = make()
    anchor = world_2d(ctrl, (300, 40))
    drag(ctrl, [(300, 40), (300, 20), (310, 0)], button=2)
    assert camera.zoom > 2  # dragging up zooms in
    np.testing.assert_allclose(world_2d(ctrl, (300, 40)), anchor)


def test_pinch_zooms_in():
    camera, ctrl = make()
    ctrl.pinch((200, 150), 0.1, view_size=SIZE)
    np.testing.assert_allclose(camera.zoom, 2 / 0.9)


def test_modified_2d_drag_is_ignored():
    camera, ctrl = make()
    before = camera.model_dump()
    drag(ctrl, [(0, 0), (50, 50)], button=1, mods=('Shift',))
    assert camera.model_dump() == before


def test_mouse_pan_toggle_gates_drags():
    camera, ctrl = make(mouse_pan=False)
    before = camera.model_dump()
    assert not ctrl.mouse_press((0, 0), 1, view_size=SIZE)
    assert not ctrl.mouse_move((50, 50), {1}, view_size=SIZE)
    drag(ctrl, [(0, 0), (0, 50)], button=2)
    assert camera.model_dump() == before
    assert ctrl.mouse_wheel((0, 0), (0, 1), view_size=SIZE)


def test_mouse_zoom_toggle_gates_wheel_and_pinch():
    camera, ctrl = make(mouse_zoom=False)
    assert not ctrl.mouse_wheel((0, 0), (0, 1), view_size=SIZE)
    assert not ctrl.pinch((0, 0), 0.1, view_size=SIZE)
    assert camera.zoom == 2


def test_move_without_press_is_ignored():
    camera, ctrl = make()
    before = camera.model_dump()
    assert not ctrl.mouse_move((50, 50), {1}, view_size=SIZE)
    assert camera.model_dump() == before


@pytest.mark.parametrize('orientation', ORIENTATIONS)
def test_arcball_quat_round_trip(orientation):
    angles = (10.0, -25.0, 40.0)
    q = angles_to_arcball_quat(angles, orientation)
    np.testing.assert_allclose(np.linalg.norm(q), 1)
    back = arcball_quat_to_angles(q, orientation)
    camera = Camera(angles=back, orientation=orientation)
    ref = Camera(angles=angles, orientation=orientation)
    np.testing.assert_allclose(
        camera.view_direction, ref.view_direction, atol=1e-9
    )
    np.testing.assert_allclose(
        camera.up_direction, ref.up_direction, atol=1e-9
    )


@pytest.mark.parametrize('orientation', ORIENTATIONS)
def test_3d_rotation_reverses_along_same_path(orientation):
    camera, ctrl = make(3, orientation, angles=(10, -25, 40))
    ref = (camera.view_direction, camera.up_direction)
    path = [(200, 150), (230, 140), (260, 100)]
    ctrl.mouse_press(path[0], 1, view_size=SIZE)
    for p in path + path[::-1]:
        ctrl.mouse_move(p, {1}, view_size=SIZE)
    ctrl.mouse_release(path[0], 1, view_size=SIZE)
    np.testing.assert_allclose(
        (camera.view_direction, camera.up_direction), ref, atol=1e-9
    )


def test_3d_rotation_picks_up_external_angle_change_mid_drag():
    camera, ctrl = make(3, angles=(10, -25, 40))
    ctrl.mouse_press((200, 150), 1, view_size=SIZE)
    ctrl.mouse_move((200, 150), {1}, view_size=SIZE)
    camera.angles = (0, 0, 0)
    ctrl.mouse_move((200, 150), {1}, view_size=SIZE)  # zero-length step
    np.testing.assert_allclose(
        camera.view_direction, Camera().view_direction, atol=1e-9
    )


def test_3d_right_drag_zoom_is_relative_to_drag_start():
    camera, ctrl = make(3)
    drag(ctrl, [(0, 100), (0, 50), (0, 0)], button=2)
    np.testing.assert_allclose(camera.zoom, 2 / 1.007**-100)


@pytest.mark.parametrize('orientation', ORIENTATIONS)
def test_3d_shift_pan_moves_in_view_plane(orientation):
    camera, ctrl = make(3, orientation, angles=(10, -25, 40))
    start = np.array(camera.center)
    drag(ctrl, [(200, 150), (260, 100)], button=1, mods=('Shift',))
    delta = np.array(camera.center) - start
    assert np.linalg.norm(delta) > 0
    np.testing.assert_allclose(
        np.dot(delta, camera.view_direction), 0, atol=1e-9
    )


def test_3d_fov_drag_is_clamped():
    camera, ctrl = make(3, perspective=10)
    drag(ctrl, [(0, 0), (0, 500)], button=2, mods=('Shift',))
    assert camera.perspective == 0
    drag(ctrl, [(0, 0), (0, -2000)], button=2, mods=('Shift',))
    assert camera.perspective == 180


def test_3d_wheel_zoom():
    camera, ctrl = make(3)
    ctrl.mouse_wheel((0, 0), (0, 2), view_size=SIZE)
    np.testing.assert_allclose(camera.zoom, 2 * 1.1**2)


def test_ndisplay_change_mid_drag_ends_the_drag():
    camera, ctrl = make(2)
    dims = ctrl.dims
    ctrl.mouse_press((100, 100), 1, view_size=SIZE)
    ctrl.mouse_move((120, 100), {1}, view_size=SIZE)
    dims.ndisplay = 3
    before = camera.model_dump()
    assert not ctrl.mouse_move((200, 150), {1}, view_size=SIZE)
    assert not ctrl.mouse_move((220, 150), {1}, view_size=SIZE)
    assert camera.model_dump() == before
