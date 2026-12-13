"""Backend-neutral mouse interaction for the napari camera.

The :class:`CameraController` turns pointer input (press, move, release,
wheel and pinch) into changes of the :class:`~napari.components.Camera`
model. It does not depend on any rendering backend: positions are in
logical pixels relative to the top-left corner of the view being
interacted with, and the only output is the camera model itself.

The gestures deliberately reproduce VisPy's ``PanZoomCamera`` (2D) and
``ArcballCamera`` (3D) numerically, including their quirks, so that
routing a backend through this controller changes nothing for users:

2D
    left drag pans; right drag zooms about the press position; wheel and
    pinch zoom about the cursor.
3D
    left drag rotates (arcball); right drag zooms; shift + left drag pans;
    shift + right drag changes the field of view; wheel and pinch zoom.

As in napari today, ``Camera.mouse_pan`` gates every drag gesture
(including right-drag zoom and rotation) and ``Camera.mouse_zoom`` gates
wheel and pinch zoom.

This module is private while the API settles.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

from napari.utils.camera_orientations import (
    HorizontalAxisOrientation,
    VerticalAxisOrientation,
    angles_from_view_and_up_directions,
    view_and_up_directions_from_angles,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from napari.components import Camera, Dims
    from napari.utils.camera_orientations import AxesOrientation3D

__all__ = ['CameraController']

LEFT, RIGHT, MIDDLE = 1, 2, 3

#: Per-pixel zoom factor for drags and wheel in 2D (VisPy ``zoom_factor``).
ZOOM_FACTOR = 0.007
#: Per-wheel-step zoom factor in 3D (VisPy ``PerspectiveCamera``).
WHEEL_ZOOM_3D = 1.1
#: Pixels of vertical drag per degree of field of view.
FOV_PIXELS_PER_DEGREE = 5.0


# --------------------------------------------------------------------------
# Rotation helpers. The arcball works on a quaternion in the frame VisPy's
# ArcballCamera uses, so drags produce exactly the same rotation as today.
# Quaternions are numpy arrays ordered (w, x, y, z).
# --------------------------------------------------------------------------


def _flip_factors_3d(orientation: AxesOrientation3D) -> np.ndarray:
    """Return +-1 per xyz axis relative to the arcball frame's default."""
    default_xyz = ('right', 'down', 'away')
    return np.array(
        [
            -1.0 if ori != default else 1.0
            for ori, default in zip(
                orientation[::-1], default_xyz, strict=True
            )
        ]
    )


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2,
            w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2,
        ]
    )


def _arcball(xy: np.ndarray, wh: np.ndarray) -> np.ndarray:
    """Map a view position onto the arcball sphere as a pure quaternion.

    Adapted from VisPy (``vispy.scene.cameras.arcball._arcball``), itself
    adapted from the linalg library (c) 2010-2015 Renaud Blanch, BSD-3.
    """
    w, h = wh
    r = (w + h) / 2.0
    x = -(2.0 * xy[0] - w) / r
    y = (2.0 * xy[1] - h) / r
    n = np.sqrt(x * x + y * y)
    if n > 1.0:
        return np.array([0.0, x / n, y / n, 0.0])
    return np.array([0.0, x, y, np.sqrt(1.0 - n * n)])


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix (rows: right, forward, up) for an arcball quaternion.

    The arcball frame permutes the vector part as (x, z, y); see napari#8281.
    """
    from scipy.spatial.transform import Rotation

    w, x, y, z = q
    return Rotation.from_quat([x, z, y, w]).as_matrix().T


def _matrix_to_quat(matrix: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    qx, qy, qz, qw = Rotation.from_matrix(matrix.T).as_quat()
    return np.array([qw, qx, qz, qy])


def angles_to_arcball_quat(
    angles: Sequence[float], orientation: AxesOrientation3D
) -> np.ndarray:
    """Return the arcball-frame quaternion for napari camera angles."""
    view, up = view_and_up_directions_from_angles(tuple(angles), orientation)
    factors = _flip_factors_3d(orientation)
    view_row = factors * np.asarray(view)[::-1]
    up_row = factors * np.asarray(up)[::-1]
    matrix = np.stack([np.cross(view_row, up_row), view_row, up_row])
    return _matrix_to_quat(matrix)


def arcball_quat_to_angles(
    q: np.ndarray, orientation: AxesOrientation3D
) -> tuple[float, float, float]:
    """Return napari camera angles for an arcball-frame quaternion."""
    matrix = _quat_to_matrix(q)
    factors = _flip_factors_3d(orientation)
    view = tuple((factors * matrix[1])[::-1])
    up = tuple((factors * matrix[2])[::-1])
    return angles_from_view_and_up_directions(view, up, orientation)


def _vec2(values: Sequence[float]) -> np.ndarray:
    return np.asarray(values, dtype=float)[:2]


def _modifier_names(modifiers: Collection[object]) -> set[str]:
    return {str(getattr(m, 'name', m)).lower() for m in modifiers}


class _Gestures(Protocol):
    """Gestures for one display mode. The controller picks one per event."""

    def begin(self) -> None:
        """Forget per-drag state; called when a drag starts or ends."""

    def drag(
        self,
        press: np.ndarray,
        last: np.ndarray,
        pos: np.ndarray,
        buttons: set[int],
        mods: set[str],
        size: np.ndarray,
    ) -> bool:
        """Apply one drag step. Return True if the camera changed."""

    def wheel(self, pos: np.ndarray, dy: float, size: np.ndarray) -> None:
        """Zoom by ``dy`` wheel steps at ``pos``."""

    def pinch(self, pos: np.ndarray, factor: float, size: np.ndarray) -> None:
        """Multiply zoom by ``factor`` at ``pos``."""


class CameraController:
    """Apply pointer gestures to a camera model.

    Tracks the press and previous positions, applies the camera's
    ``mouse_pan`` / ``mouse_zoom`` toggles, and hands each event to the
    gestures for the current display mode: :class:`_PanZoomGestures` in 2D
    (like VisPy's ``PanZoomCamera``) and :class:`_ArcballGestures` in 3D
    (like ``ArcballCamera``).

    Parameters
    ----------
    camera : napari.components.Camera
        The camera model to update.
    dims : napari.components.Dims
        Used to read ``ndisplay`` at the time of each event.

    Notes
    -----
    Every method takes ``view_size`` as ``(width, height)`` in logical
    pixels and positions as ``(x, y)`` relative to the view's top-left
    corner. In a grid, pass the size and local position of the view under
    the pointer. Each method returns True if the event changed (or started
    changing) the camera, so a backend can mark it handled.
    """

    def __init__(self, camera: Camera, dims: Dims) -> None:
        self.camera = camera
        self.dims = dims
        self._gestures: dict[int, _Gestures] = {
            2: _PanZoomGestures(camera),
            3: _ArcballGestures(camera),
        }
        self._press_pos: np.ndarray | None = None
        self._last_pos: np.ndarray | None = None
        self._drag_gestures: _Gestures | None = None

    @property
    def _current(self) -> _Gestures:
        return self._gestures[3 if self.dims.ndisplay == 3 else 2]

    def mouse_press(
        self,
        pos: Sequence[float],
        button: int,
        modifiers: Collection[object] = (),
        *,
        view_size: Sequence[float],
    ) -> bool:
        """Start a drag. Returns True if a camera drag may follow."""
        self._press_pos = _vec2(pos)
        self._last_pos = self._press_pos
        self._drag_gestures = self._current
        self._drag_gestures.begin()
        return self.camera.mouse_pan

    def mouse_move(
        self,
        pos: Sequence[float],
        buttons: Collection[int],
        modifiers: Collection[object] = (),
        *,
        view_size: Sequence[float],
    ) -> bool:
        """Continue a drag started by :meth:`mouse_press`."""
        if self._press_pos is None or self._drag_gestures is None:
            return False
        p2 = _vec2(pos)
        last = self._last_pos if self._last_pos is not None else p2
        self._last_pos = p2
        if self._drag_gestures is not self._current:
            # ndisplay changed mid-drag: end the drag
            self.mouse_release()
            return False
        size = _vec2(view_size)
        if not self.camera.mouse_pan or np.any(size <= 0):
            return False
        return self._drag_gestures.drag(
            self._press_pos,
            last,
            p2,
            set(buttons),
            _modifier_names(modifiers),
            size,
        )

    def mouse_release(
        self,
        pos: Sequence[float] | None = None,
        button: int | None = None,
        modifiers: Collection[object] = (),
        *,
        view_size: Sequence[float] | None = None,
    ) -> bool:
        """End the current drag."""
        dragging = self._press_pos is not None
        if self._drag_gestures is not None:
            self._drag_gestures.begin()
        self._press_pos = None
        self._last_pos = None
        self._drag_gestures = None
        return dragging and self.camera.mouse_pan

    def mouse_wheel(
        self,
        pos: Sequence[float],
        delta: Sequence[float],
        *,
        view_size: Sequence[float],
    ) -> bool:
        """Zoom by a wheel step. ``delta`` is ``(dx, dy)`` in wheel steps."""
        if not self.camera.mouse_zoom:
            return False
        self._current.wheel(_vec2(pos), float(delta[1]), _vec2(view_size))
        return True

    def pinch(
        self,
        pos: Sequence[float],
        scale: float,
        *,
        view_size: Sequence[float],
    ) -> bool:
        """Zoom by a trackpad pinch step (Qt ``ZoomNativeGesture`` value)."""
        if not self.camera.mouse_zoom:
            return False
        factor = 1.0 / (1.0 - float(scale))
        self._current.pinch(_vec2(pos), factor, _vec2(view_size))
        return True


class _PanZoomGestures:
    """2D: left drag pans, right drag zooms about the press point, wheel and
    pinch zoom about the cursor."""

    def __init__(self, camera: Camera) -> None:
        self.camera = camera

    def begin(self) -> None:
        pass

    def drag(
        self,
        press: np.ndarray,
        last: np.ndarray,
        pos: np.ndarray,
        buttons: set[int],
        mods: set[str],
        size: np.ndarray,
    ) -> bool:
        if mods:
            return False
        if LEFT in buttons:
            delta = self._view_to_world(last, size) - self._view_to_world(
                pos, size
            )
            self._set_center(np.asarray(self.camera.center[-2:]) + delta)
            return True
        if RIGHT in buttons:
            factor = (1 + ZOOM_FACTOR) ** (last[1] - pos[1])
            self._zoom_about(factor, press, size)
            return True
        return False

    def wheel(self, pos: np.ndarray, dy: float, size: np.ndarray) -> None:
        self._zoom_about((1 + ZOOM_FACTOR) ** (30 * dy), pos, size)

    def pinch(self, pos: np.ndarray, factor: float, size: np.ndarray) -> None:
        self._zoom_about(factor, pos, size)

    def _flips(self) -> np.ndarray:
        vertical, horizontal = self.camera.orientation2d
        return np.array(
            [
                -1.0 if vertical == VerticalAxisOrientation.UP else 1.0,
                -1.0 if horizontal == HorizontalAxisOrientation.LEFT else 1.0,
            ]
        )

    def _view_to_world(self, pos: np.ndarray, size: np.ndarray) -> np.ndarray:
        """Map an (x, y) view position to displayed (row, col) world coords."""
        yx = pos[1::-1]
        half_hw = size[1::-1] / 2
        return (yx - half_hw) * self._flips() / self.camera.zoom + np.asarray(
            self.camera.center[-2:]
        )

    def _set_center(self, center_yx: np.ndarray) -> None:
        self.camera.center = (
            self.camera.center[0],
            float(center_yx[0]),
            float(center_yx[1]),
        )

    def _zoom_about(
        self, factor: float, pos: np.ndarray, size: np.ndarray
    ) -> None:
        """Multiply zoom by ``factor`` keeping the world point at ``pos`` fixed."""
        anchor = self._view_to_world(pos, size)
        center = np.asarray(self.camera.center[-2:])
        self._set_center(anchor + (center - anchor) / factor)
        self.camera.zoom = self.camera.zoom * factor


class _ArcballGestures:
    """3D: left drag rotates, right drag zooms, shift + left drag pans,
    shift + right drag changes the field of view, wheel and pinch zoom."""

    def __init__(self, camera: Camera) -> None:
        self.camera = camera
        self.begin()

    def begin(self) -> None:
        # values captured on the first move of a drag
        self._start_zoom: float | None = None
        self._start_fov: float | None = None
        self._start_center: np.ndarray | None = None
        self._pan_quat: np.ndarray | None = None
        self._rotate_last: np.ndarray | None = None
        # quaternion accumulated during a rotation drag, and the angles we
        # last wrote, so external changes mid-drag are picked up
        self._quat: np.ndarray | None = None
        self._quat_angles: tuple[float, float, float] | None = None

    def drag(
        self,
        press: np.ndarray,
        last: np.ndarray,
        pos: np.ndarray,
        buttons: set[int],
        mods: set[str],
        size: np.ndarray,
    ) -> bool:
        if LEFT in buttons and RIGHT in buttons:
            return False
        d = pos - press
        if LEFT in buttons and not mods:
            self._rotate(pos, size)
            return True
        if RIGHT in buttons and not mods:
            if self._start_zoom is None:
                self._start_zoom = self.camera.zoom
            self.camera.zoom = self._start_zoom / (1 + ZOOM_FACTOR) ** d[1]
            return True
        if LEFT in buttons and 'shift' in mods:
            self._pan(press, pos, size)
            return True
        if RIGHT in buttons and 'shift' in mods:
            if self._start_fov is None:
                self._start_fov = self.camera.perspective
            fov = self._start_fov - d[1] / FOV_PIXELS_PER_DEGREE
            self.camera.perspective = min(180.0, max(0.0, fov))
            return True
        return False

    def wheel(self, pos: np.ndarray, dy: float, size: np.ndarray) -> None:
        self.camera.zoom = self.camera.zoom * WHEEL_ZOOM_3D**dy

    def pinch(self, pos: np.ndarray, factor: float, size: np.ndarray) -> None:
        self.camera.zoom = self.camera.zoom * factor

    def _current_quat(self) -> np.ndarray:
        angles = tuple(self.camera.angles)
        if self._quat is None or self._quat_angles != angles:
            self._quat = angles_to_arcball_quat(
                angles, self.camera.orientation
            )
        return self._quat

    def _rotate(self, p2: np.ndarray, size: np.ndarray) -> None:
        p1 = p2 if self._rotate_last is None else self._rotate_last
        q = _quat_mul(
            _quat_mul(_arcball(p2, size), _arcball(p1, size)),
            self._current_quat(),
        )
        self._rotate_last = p2
        self._quat = q
        self.camera.angles = arcball_quat_to_angles(q, self.camera.orientation)
        # read back: the model may normalise the stored angles
        self._quat_angles = tuple(self.camera.angles)

    def _pan(self, p1: np.ndarray, p2: np.ndarray, size: np.ndarray) -> None:
        from scipy.spatial.transform import Rotation

        if self._start_center is None or self._pan_quat is None:
            self._start_center = np.asarray(self.camera.center, dtype=float)
            self._pan_quat = angles_to_arcball_quat(
                self.camera.angles, self.camera.orientation
            )
        # the arcball camera's scale factor is the smaller view side / zoom
        scale_factor = np.min(size) / self.camera.zoom
        dist = (p1 - p2) / np.mean(size) * scale_factor
        dist[1] *= -1
        # VisPy rotates the screen offset by the *inverse* of the quaternion
        # axis-angle, here without the (x, z, y) permutation used elsewhere.
        w, x, y, z = self._pan_quat
        angle = 2 * np.arccos(np.clip(w, -1.0, 1.0))
        norm = np.sqrt(x * x + y * y + z * z)
        axis = np.array([x, y, z]) / norm if norm else np.array([1.0, 0, 0])
        a, b, c = (
            Rotation.from_rotvec(angle * axis)
            .inv()
            .apply([dist[0], dist[1], 0.0])
        )
        delta_xyz = np.array([a, c, b]) * _flip_factors_3d(
            self.camera.orientation
        )
        z, y, x = self._start_center + delta_xyz[::-1]
        self.camera.center = (float(z), float(y), float(x))
