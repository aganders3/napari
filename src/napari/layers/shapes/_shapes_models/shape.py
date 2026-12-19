from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from functools import cached_property
from typing import Literal, Self

import numpy as np
import numpy.typing as npt

from napari.layers.shapes._accelerated_triangulate_dispatch import (
    remove_path_duplicates,
)
from napari.layers.shapes._shapes_utils import (
    _save_failed_triangulation,
    find_planar_axis,
    is_collinear,
    path_to_indices,
    poly_to_indices,
    triangulate_edge,
    triangulate_face,
    triangulate_face_and_edges,
    triangulate_face_triangle,
    triangulate_face_vispy,
)
from napari.layers.shapes.shape_types import (
    BoxArray,
    CoordinateArray,
    TriangleArray,
)
from napari.utils.shapes_renderer import ShapesRenderer
from napari.utils.triangulation_backend import TriangulationBackend

try:
    import bermuda
except ImportError:
    bermuda = None

try:
    from PartSegCore_compiled_backend import (
        triangulate as partsegcore_triangulate,
    )
except ImportError:
    partsegcore_triangulate = None


TRIANGULATION_BACKEND = TriangulationBackend.pure_python
# (see napari.utils.shapes_renderer)
SHAPES_RENDERER = ShapesRenderer.mesh


def _meshes_enabled() -> bool:
    """Whether shapes are triangulated (only the mesh renderer needs it)."""
    return ShapesRenderer.mesh == SHAPES_RENDERER


def _is_orthogonal(transform: npt.NDArray) -> bool:
    """Check if a linear transform is a rotation and/or a reflection."""
    return np.allclose(transform @ transform.T, np.eye(transform.shape[0]))


def _segments(path: npt.NDArray, closed: bool) -> tuple[npt.NDArray, ...]:
    """Start and end points of the segments of a path."""
    if closed and len(path) > 2:
        return path, np.roll(path, -1, axis=0)
    return path[:-1], path[1:]


def _point_segment_distance(point, a, b) -> npt.NDArray:
    """Distance from a point to each segment a-b."""
    e = b - a
    ee = np.maximum(np.einsum('ij,ij->i', e, e), 1e-30)
    t = np.clip(np.einsum('ij,ij->i', point - a, e) / ee, 0, 1)
    return np.linalg.norm(point - a - t[:, None] * e, axis=1)


def _ray_segment_distance(position, direction, a, b):
    """Distance from a ray to each segment a-b, and the ray parameter of
    the closest point (direction: unit vector)."""
    e = b - a
    w0 = position - a
    ee = np.einsum('ij,ij->i', e, e)
    re = e @ direction
    den = ee - re * re
    s = np.where(
        den > 1e-12 * np.maximum(ee, 1e-30),
        (np.einsum('ij,ij->i', e, w0) - re * (w0 @ direction))
        / np.where(den > 0, den, 1),
        0.0,
    )
    s = np.clip(s, 0, 1)
    q = a + s[:, None] * e
    t = (q - position) @ direction
    d = np.linalg.norm(position + t[:, None] * direction - q, axis=1)
    return d, t


def _inside_polygon(point, a, b) -> bool:
    """Even-odd test of a 2D point against the edges a-b of a polygon."""
    ay, by = a[:, 1], b[:, 1]
    y = point[1]
    crosses = (ay > y) != (by > y)
    if not crosses.any():
        return False
    a, b = a[crosses], b[crosses]
    x = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return bool(np.count_nonzero(x > point[0]) % 2)


def path_plane(path) -> tuple[npt.NDArray, npt.NDArray] | None:
    """(point, unit normal) of the plane of a 3D path, or None if it is not
    planar (or degenerate)."""
    path = np.asarray(path, dtype=float)
    if len(path) < 3:
        return None
    center = path.mean(axis=0)
    _, sv, vt = np.linalg.svd(path - center, full_matrices=False)
    if sv[1] <= 1e-9 * max(sv[0], 1e-30):
        return None  # collinear
    if sv[2] > 1e-5 * sv[0]:
        return None
    return center, vt[2]


class Shape(ABC):
    """Base class for a single shape

    Parameters
    ----------
    data : (N, D) array
        Vertices specifying the shape.
    edge_width : float
        thickness of lines and edges.
    z_index : int
        Specifier of z order priority. Shapes with higher z order are displayed
        ontop of others.
    dims_order : (D,) list
        Order that the dimensions are to be rendered in.
    ndisplay : int
        Number of displayed dimensions.

    Attributes
    ----------
    data : (N, D) array
        Vertices specifying the shape.
    data_displayed : (N, 2) array
        Vertices of the shape that are currently displayed. Only 2D rendering
        currently supported.
    edge_width : float
        thickness of lines and edges.
    name : str
        Name of shape type.
    z_index : int
        Specifier of z order priority. Shapes with higher z order are displayed
        ontop of others.
    dims_order : (D,) list
        Order that the dimensions are rendered in.
    ndisplay : int
        Number of dimensions to be displayed, must be 2 as only 2D rendering
        currently supported.
    displayed : tuple
        List of dimensions that are displayed.
    not_displayed : tuple
        List of dimensions that are not displayed.
    slice_key : (2, M) array
        Min and max values of the M non-displayed dimensions, useful for
        slicing multidimensional shapes.

    Notes
    -----
    _closed : bool
        Bool if shape edge is a closed path or not
    _box : np.ndarray
        9x2 array of vertices of the interaction box. The first 8 points are
        the corners and midpoints of the box in clockwise order starting in the
        upper-left corner. The last point is the center of the box
    _face_vertices : np.ndarray
        Qx2 array of vertices of all triangles for the shape face
    _face_triangles : np.ndarray
        Px3 array of vertex indices that form the triangles for the shape face
    _edge_vertices : np.ndarray
        Rx2 array of centers of vertices of triangles for the shape edge.
        These values should be added to the scaled `_edge_offsets` to get the
        actual vertex positions. The scaling corresponds to the width of the
        edge
    _edge_offsets : np.ndarray
        Sx2 array of offsets of vertices of triangles for the shape edge. For
        These values should be scaled and added to the `_edge_vertices` to get
        the actual vertex positions. The scaling corresponds to the width of
        the edge
    _edge_triangles : np.ndarray
        Tx3 array of vertex indices that form the triangles for the shape edge
    _filled : bool
        Flag if array is filled or not.
    _edge_path : np.ndarray
        Nx(ndisplay) array of the vertices of the outline of the shape, as
        drawn (e.g. sampled along an ellipse or a spline). The face of a
        filled shape is the inside of its outline (even-odd rule).
    _edge_closed : bool
        Whether the outline is closed (from the last vertex to the first).
    """

    slice_key: np.ndarray[tuple[Literal[2], int], np.dtype[np.int64]]

    def __init__(
        self,
        *,
        shape_type='rectangle',
        edge_width=1,
        z_index=0,
        dims_order=None,
        ndisplay=2,
    ) -> None:
        self._dims_order = dims_order or list(range(2))
        self._ndisplay = ndisplay
        self.slice_key: npt.NDArray

        self._face_vertices: CoordinateArray = np.empty(
            (0, self.ndisplay), dtype=np.float32
        )
        self._face_triangles: TriangleArray = np.empty((0, 3), dtype=np.uint32)  # pyrefly: ignore [bad-assignment]
        self._edge_vertices: CoordinateArray = np.empty(
            (0, self.ndisplay), dtype=np.float32
        )
        self._edge_offsets: CoordinateArray = np.empty(
            (0, self.ndisplay), dtype=np.float32
        )
        self._edge_triangles: TriangleArray = np.empty((0, 3), dtype=np.uint32)  # pyrefly: ignore [bad-assignment]
        self._edge_path: CoordinateArray = np.empty(
            (0, self.ndisplay), dtype=np.float32
        )
        self._edge_closed = True
        self._box: BoxArray = np.empty((9, 2), dtype=np.float32)

        self._closed = False
        self._filled = True
        self.edge_width = edge_width
        self.z_index = z_index
        self.name = ''

        self._data: npt.NDArray
        self._bounding_box = np.empty((0, self.ndisplay))

    def __new__(cls, *args, **kwargs) -> Self:
        if (
            TRIANGULATION_BACKEND
            in {
                TriangulationBackend.bermuda,
                TriangulationBackend.fastest_available,
            }
            and bermuda is not None
        ):
            cls._set_meshes = cls._set_meshes_compiled_bermuda
            cls._triangulate_edge = cls._triangulate_edge_bermuda
        elif (
            TRIANGULATION_BACKEND
            in {
                TriangulationBackend.partsegcore,
                TriangulationBackend.fastest_available,
            }
            and partsegcore_triangulate is not None
        ):
            cls._set_meshes = cls._set_meshes_compiled_partseg
            cls._triangulate_edge = cls._triangulate_edge_partseg
        elif (
            TRIANGULATION_BACKEND
            in {
                TriangulationBackend.triangle,
                TriangulationBackend.fastest_available,
            }
            and 'triangle' in sys.modules
        ):
            cls._set_meshes = cls._set_meshes_triangle
        else:
            cls._set_meshes = cls._set_meshes_py
        return super().__new__(cls)

    @property
    @abstractmethod
    def data(self):
        # user writes own docstring
        raise NotImplementedError

    @data.setter
    @abstractmethod
    def data(self, data):
        raise NotImplementedError

    @abstractmethod
    def _update_displayed_data(self) -> None:
        raise NotImplementedError

    @property
    def ndisplay(self):
        """int: Number of displayed dimensions."""
        return self._ndisplay

    @ndisplay.setter
    def ndisplay(self, ndisplay) -> None:
        if self.ndisplay == ndisplay:
            return
        self._ndisplay = ndisplay
        self._update_displayed_data()

    @property
    def dims_order(self):
        """(D,) list: Order that the dimensions are rendered in."""
        return self._dims_order

    @dims_order.setter
    def dims_order(self, dims_order) -> None:
        if self.dims_order == dims_order:
            return
        self._dims_order = dims_order
        self._update_displayed_data()

    @cached_property
    def dims_displayed(self):
        """tuple: Dimensions that are displayed."""
        return self.dims_order[-self.ndisplay :]

    @property
    def bounding_box(self) -> np.ndarray:
        """(2, N) array, bounding box of the object."""
        # We add +-0.5 to handle edge width
        return self._bounding_box[:, self.dims_displayed] + [
            [-0.5 * self.edge_width],
            [0.5 * self.edge_width],
        ]

    @property
    def dims_not_displayed(self):
        """tuple: Dimensions that are not displayed."""
        return self.dims_order[: -self.ndisplay]

    @cached_property
    def data_displayed(self) -> CoordinateArray:
        """(N, 2) array: Vertices of the shape that are currently displayed."""
        return self.data[:, self.dims_displayed]

    @property
    def edge_width(self):
        """float: thickness of lines and edges."""
        return self._edge_width

    @edge_width.setter
    def edge_width(self, edge_width) -> None:
        self._edge_width = edge_width

    @property
    def z_index(self):
        """int: z order priority of shape. Shapes with higher z order displayed
        ontop of others.
        """
        return self._z_index

    @z_index.setter
    def z_index(self, z_index) -> None:
        self._z_index = z_index

    @property
    def vertices_count(self) -> int:
        """int: Number of vertices in the shape."""
        return self._edge_vertices.shape[0] + self._face_vertices.shape[0]

    @property
    def triangles_count(self) -> int:
        """int: Number of triangles in the shape."""
        return self._face_triangles.shape[0] + self._edge_triangles.shape[0]

    @property
    def face_triangles_count(self) -> int:
        """int: Number of triangles in the face of the shape."""
        return self._face_triangles.shape[0]

    @property
    def face_vertices_count(self) -> int:
        """int: Number of vertices in the face of the shape."""
        return self._face_vertices.shape[0]

    @property
    def edge_triangles_count(self) -> int:
        """int: Number of triangles in the edge of the shape."""
        return self._edge_triangles.shape[0]

    @property
    def edge_vertices_count(self) -> int:
        """int: Number of vertices in the edge of the shape."""
        return self._edge_vertices.shape[0]

    def _set_empty_edge(self) -> None:
        self._edge_vertices = np.empty((0, self.ndisplay), dtype=np.float32)
        self._edge_offsets = np.empty((0, self.ndisplay), dtype=np.float32)
        self._edge_triangles = np.empty((0, 3), dtype=np.uint32)  # pyrefly: ignore [bad-assignment]

    def _set_empty_meshes(self) -> None:
        self._set_empty_edge()
        self._set_empty_face()

    def _set_empty_face(self) -> None:
        self._face_vertices = np.empty((0, self.ndisplay), dtype=np.float32)
        self._face_triangles = np.empty((0, 3), dtype=np.uint32)  # pyrefly: ignore [bad-assignment]

    def _set_meshes_compiled_3d(
        self,
        data: CoordinateArray,
        closed: bool = True,
        face: bool = True,
        edge: bool = True,
    ) -> None:
        if face:
            face_triangles, face_vertices = (
                bermuda.triangulate_polygons_face_3d([data])  # pyrefly: ignore [missing-attribute]
            )
            self._face_vertices = face_vertices
            self._face_triangles = face_triangles
        else:
            self._set_empty_face()

        if edge:
            centers, offsets, edge_triangles = triangulate_edge(
                data, closed=closed
            )
            self._edge_vertices = centers
            self._edge_offsets = offsets
            self._edge_triangles = edge_triangles
        else:
            self._set_empty_edge()

    def _set_meshes(  # noqa: B027
        self,
        data: CoordinateArray,
        closed: bool = True,
        face: bool = True,
        edge: bool = True,
    ) -> None: ...

    def _set_meshes_compiled_bermuda(
        self,
        data: CoordinateArray,
        closed: bool = True,
        face: bool = True,
        edge: bool = True,
    ) -> None:
        """Sets the face and edge meshes from a set of points.

        Uses bermuda compiled backend for triangulation.

        Parameters
        ----------
        data : np.ndarray
            Nx2 or Nx3 array specifying the shape to be triangulated
        closed : bool
            Bool which determines if the edge is closed or not
        face : bool
            Bool which determines if the face need to be traingulated
        edge : bool
            Bool which determines if the edge need to be traingulated
        """
        if data.shape[1] == 3:
            self._set_meshes_compiled_3d(
                data, closed=closed, face=face, edge=edge
            )
            return

        # if we are computing both edge and face triangles, we can do so
        # with a single call to the compiled backend
        if edge and face:
            try:
                (triangles, vertices), (centers, offsets, edge_triangles) = (
                    bermuda.triangulate_polygons_with_edge([data])  # pyrefly: ignore [missing-attribute]
                )
            except BaseException as e:  # pragma: no cover
                path, text_path = _save_failed_triangulation(
                    data, backend='bermuda'
                )
                raise RuntimeError(
                    f'Triangulation failed. Data saved to {path} and {text_path}'
                ) from e

            self._edge_vertices = centers
            self._edge_offsets = offsets
            self._edge_triangles = edge_triangles
            self._face_vertices = vertices
            self._face_triangles = triangles
            return

        # otherwise, we make individual calls to specialized functions
        if edge:
            self._edge_vertices, self._edge_offsets, self._edge_triangles = (
                bermuda.triangulate_path_edge(data, closed=closed)  # pyrefly: ignore [missing-attribute]
            )
        else:
            self._set_empty_edge()
        if face:
            self._face_triangles, self._face_vertices = (
                bermuda.triangulate_polygons_face([data])  # pyrefly: ignore [missing-attribute]
            )
        else:
            self._set_empty_face()

    def _set_meshes_compiled_partseg(
        self,
        data: CoordinateArray,
        closed: bool = True,
        face: bool = True,
        edge: bool = True,
    ) -> None:
        """Sets the face and edge meshes from a set of points.

        Uses PartSegCore compiled backend for triangulation.

        Parameters
        ----------
        data : np.ndarray
            Nx2 or Nx3 array specifying the shape to be triangulated
        closed : bool
            Bool which determines if the edge is closed or not
        face : bool
            Bool which determines if the face need to be traingulated
        edge : bool
            Bool which determines if the edge need to be traingulated
        """
        if data.shape[1] == 3:
            self._set_meshes_py(data, closed=closed, face=face, edge=edge)
            return

        # if we are computing both edge and face triangles, we can do so
        # with a single call to the compiled backend
        if edge and face:
            try:
                (triangles, vertices), (centers, offsets, edge_triangles) = (
                    partsegcore_triangulate.triangulate_polygon_with_edge_numpy_li(  # pyrefly: ignore [missing-attribute]
                        [data], split_edges=True
                    )
                )
            except BaseException as e:  # pragma: no cover
                path, text_path = _save_failed_triangulation(
                    data, backend='partsegcore'
                )
                raise RuntimeError(
                    f'Triangulation failed. Data saved to {path} and {text_path}'
                ) from e

            self._edge_vertices = centers
            self._edge_offsets = offsets
            self._edge_triangles = edge_triangles
            self._face_vertices = vertices
            self._face_triangles = triangles
            return

        # otherwise, we make individual calls to specialized functions
        if edge:
            self._edge_vertices, self._edge_offsets, self._edge_triangles = (
                partsegcore_triangulate.triangulate_path_edge_numpy(  # pyrefly: ignore [missing-attribute]
                    data, closed=closed
                )
            )
        else:
            self._set_empty_edge()
        if face:
            self._face_triangles, self._face_vertices = (
                partsegcore_triangulate.triangulate_polygon_numpy_li([data])  # pyrefly: ignore [missing-attribute]
            )
        else:
            self._set_empty_face()

    def _set_meshes_triangle(
        self,
        data: CoordinateArray,
        closed: bool = True,
        face: bool = True,
        edge: bool = True,
    ) -> None:
        """Sets the face and edge meshes from a set of points.

        Uses the triangle package to triangulate the polygon face

        Parameters
        ----------
        data : np.ndarray
            Nx2 or Nx3 array specifying the shape to be triangulated
        closed : bool
            Bool which determines if the edge is closed or not
        face : bool
            Bool which determines if the face need to be traingulated
        edge : bool
            Bool which determines if the edge need to be traingulated
        """
        data = remove_path_duplicates(data, closed=closed)
        if edge and face:
            (f_vertices, f_triangles), (centers, offsets, triangles) = (
                triangulate_face_and_edges(data, triangulate_face_triangle)
            )
            self._edge_vertices = centers
            self._edge_offsets = offsets
            self._edge_triangles = triangles
            self._face_vertices = f_vertices
            self._face_triangles = f_triangles
            return

        if edge:
            centers, offsets, triangles = triangulate_edge(data, closed=closed)
            self._edge_vertices = centers
            self._edge_offsets = offsets
            self._edge_triangles = triangles
        else:
            self._set_empty_edge()
        ndim = data.shape[1]
        # this method is called right before display, on sliced data, so
        # ndim can only be 2 or 3. If 3D, shapes must be confined to a plane
        # along *some* axis. We find that axis and the plane coordinate, then
        # proceed as if 2D. If 2D, the data is passed through unchanged. And
        # if there is no planar axis, we cannot triangulate and we return an
        # empty data array
        data2d, axis, value = find_planar_axis(data)

        # set empty data as fallback
        self._set_empty_face()
        if face and not is_collinear(data2d):
            vertices, triangles = triangulate_face(
                data2d, triangulate_face_triangle
            )
            if ndim == 3 and axis is not None and value is not None:
                # axis and value can be None if data 3D but not limited to an
                # axis-aligned plane. However in that situation data2d will be
                # empty, is_collinear is True, and we will never get here. But
                # we check anyway for pyrefly's sake
                vertices = np.insert(vertices, axis, value, axis=1)
            if len(triangles) > 0:
                self._face_vertices = vertices
                self._face_triangles = triangles

    def _set_meshes_py(
        self,
        data: CoordinateArray,
        closed: bool = True,
        face: bool = True,
        edge: bool = True,
    ) -> None:
        """Sets the face and edge meshes from a set of points.

        Parameters
        ----------
        data : np.ndarray
            Nx2 or Nx3 array specifying the shape to be triangulated
        closed : bool
            Bool which determines if the edge is closed or not
        face : bool
            Bool which determines if the face need to be traingulated
        edge : bool
            Bool which determines if the edge need to be traingulated
        """
        data = remove_path_duplicates(data, closed=closed)
        if edge and face:
            (f_vertices, f_triangles), (centers, offsets, triangles) = (
                triangulate_face_and_edges(data, triangulate_face_vispy)
            )
            self._edge_vertices = centers
            self._edge_offsets = offsets
            self._edge_triangles = triangles
            self._face_vertices = f_vertices
            self._face_triangles = f_triangles
            return

        if edge:
            centers, offsets, triangles = triangulate_edge(data, closed=closed)
            self._edge_vertices = centers
            self._edge_offsets = offsets
            self._edge_triangles = triangles
        else:
            self._set_empty_edge()

        ndim = data.shape[1]
        # this method is called right before display, on sliced data, so
        # ndim can only be 2 or 3. If 3D, shapes must be confined to a plane
        # along *some* axis. We find that axis and the plane coordinate, then
        # proceed as if 2D. If 2D, the data is passed through unchanged. And
        # if there is no planar axis, we cannot triangulate and we return an
        # empty data array
        data2d, axis, value = find_planar_axis(data)

        # set empty data as fallback
        self._set_empty_face()

        if face and not is_collinear(data2d):
            vertices, triangles = triangulate_face(
                data2d, triangulate_face_vispy
            )
            if ndim == 3 and axis is not None and value is not None:
                # axis and value can be None if data 3D but not limited to an
                # axis-aligned plane. However in that situation data2d will be
                # empty, is_collinear is True, and we will never get here. But
                # we check anyway for pyrefly's sake
                vertices = np.insert(vertices, axis, value, axis=1)
            if len(triangles) > 0:
                self._face_vertices = vertices
                self._face_triangles = triangles

    def _triangulate_edge(
        self, data: CoordinateArray, closed: bool
    ) -> tuple[CoordinateArray, CoordinateArray, TriangleArray]:
        """Triangulate the edge of the shape.

        Parameters
        ----------
        data : np.ndarray
            Nx2 or Nx3 array specifying the shape to be triangulated
        closed : bool
            Bool which determines if the edge is closed or not

        Returns
        -------
        tuple
            Tuple of (centers, offsets, triangles) where centers is a 2D array
            of the centers of the triangles, offsets is a 2D array of the
            offsets of the triangles, and triangles is a 2D array of the
            triangles.
        """
        return triangulate_edge(data, closed=closed)

    def _triangulate_edge_partseg(
        self, data: CoordinateArray, closed: bool
    ) -> tuple[CoordinateArray, CoordinateArray, TriangleArray]:
        return partsegcore_triangulate.triangulate_path_edge_numpy(  # pyrefly: ignore [missing-attribute]
            data, closed=closed
        )

    def _triangulate_edge_bermuda(
        self, data: CoordinateArray, closed: bool
    ) -> tuple[CoordinateArray, CoordinateArray, TriangleArray]:
        return bermuda.triangulate_path_edge(data, closed=closed)  # pyrefly: ignore[missing-attribute]

    def _outline_points(self, data: CoordinateArray) -> CoordinateArray:
        """The outline of the shape from its vertices in some dims (data:
        (N, D))."""
        return data

    def _outline_in(self, dims) -> CoordinateArray:
        """The outline of the shape in dims (any number of them, in order;
        cached until the shape changes)."""
        outlines = self.__dict__.setdefault('_outlines', {})
        key = tuple(int(d) for d in dims)
        if key not in outlines:
            outlines[key] = np.asarray(
                self._outline_points(self.data[:, list(key)]), dtype=float
            )
        return outlines[key]

    def _set_outline(self, data: CoordinateArray, closed: bool = True) -> None:
        """Set the outline of the shape (the face is its inside, if filled)."""
        self._edge_path = np.asarray(data)
        self._edge_closed = closed

    def _hit(self, coord: npt.NDArray) -> bool:
        """Whether a displayed 2D point is on the shape (its face if it is
        filled, or its edge)."""
        path = self._edge_path
        if len(path) < 2:
            return False
        coord = np.asarray(coord, dtype=float)
        a, b = _segments(path, self._edge_closed)
        if self._filled and self._edge_closed and _inside_polygon(coord, a, b):
            return True
        hw = 0.5 * self.edge_width
        return bool(np.any(_point_segment_distance(coord, a, b) <= hw))

    def _plane(self) -> tuple[npt.NDArray, npt.NDArray] | None:
        """(point, unit normal) of the plane of a displayed 3D outline, or
        None if it is not planar (or degenerate); cached with the outline."""
        cached = self.__dict__.get('_edge_plane')
        if cached is None or cached[0] is not self._edge_path:
            cached = (self._edge_path, path_plane(self._edge_path))
            self.__dict__['_edge_plane'] = cached
        return cached[1]

    def _intersect_ray(
        self, position: npt.NDArray, direction: npt.NDArray
    ) -> float | None:
        """Ray parameter (along the unit direction) of the first point of
        the displayed 3D shape hit by the ray, or None."""
        path = np.asarray(self._edge_path, dtype=float)
        if len(path) < 2:
            return None
        best = None
        plane = self._plane() if self._filled and self._edge_closed else None
        if plane is not None:
            point, normal = plane
            dn = direction @ normal
            if abs(dn) > 1e-12:
                t = (point - position) @ normal / dn
                hit = position + t * direction
                # in the plane: drop its most normal axis
                keep = np.delete(np.arange(3), np.argmax(np.abs(normal)))
                a, b = _segments(path, True)
                if _inside_polygon(hit[keep], a[:, keep], b[:, keep]):
                    best = t
        a, b = _segments(path, self._edge_closed)
        d, t = _ray_segment_distance(position, direction, a, b)
        on = d <= 0.5 * self.edge_width
        if on.any():
            t_edge = float(t[on].min())
            best = t_edge if best is None else min(best, t_edge)
        return best

    def _all_triangles(
        self,
    ) -> np.ndarray[tuple[int, Literal[3], int], np.dtype[np.floating]]:
        """Return all triangles for the shape

        Returns
        -------
        np.ndarray
            Nx3xD array of vertex coordinates that form the triangles for the shape
        """
        return np.vstack(
            [
                self._face_vertices[self._face_triangles],
                (self._edge_vertices + self.edge_width * self._edge_offsets)[
                    self._edge_triangles
                ],
            ]
        )

    def transform(self, transform: npt.NDArray) -> None:
        """Performs a linear transform on the shape

        Parameters
        ----------
        transform : np.ndarray
            2x2 array specifying linear transform.
        """
        self._box = self._box @ transform.T
        self._data[:, self.dims_displayed] = (
            self._data[:, self.dims_displayed] @ transform.T
        )
        self._face_vertices = self._face_vertices @ transform.T
        # (an affine transform of the outline is the outline of the
        # transformed shape)
        self._edge_path = (self._edge_path @ transform.T).astype(
            self._edge_path.dtype
        )
        self.__dict__.pop('data_displayed', None)  # clear cache
        if _is_orthogonal(transform):
            # Rotations and reflections preserve lengths and angles, so the
            # edge triangulation stays valid and only needs to be moved.
            self._edge_vertices = self._edge_vertices @ transform.T
            self._edge_offsets = self._edge_offsets @ transform.T
        elif _meshes_enabled():
            # Other transforms change the angles between segments, so the
            # edge joins need to be recomputed.
            points = self.data_displayed
            points = remove_path_duplicates(points, closed=self._closed)
            centers, offsets, triangles = self._triangulate_edge(
                points, closed=self._closed
            )
            self._edge_vertices = centers
            self._edge_offsets = offsets
            self._edge_triangles = triangles
        self._bounding_box = np.array(
            [
                np.min(self._data, axis=0),
                np.max(self._data, axis=0),
            ]
        )
        self._clean_cache()

    def shift(self, shift: npt.NDArray) -> None:
        """Performs a 2D shift on the shape

        Parameters
        ----------
        shift : np.ndarray
            length 2 array specifying shift of shapes.
        """
        shift = np.array(shift)

        self._face_vertices = self._face_vertices + shift
        self._edge_vertices = self._edge_vertices + shift
        self._edge_path = (self._edge_path + shift).astype(
            self._edge_path.dtype
        )
        self._box = self._box + shift
        self._data[:, self.dims_displayed] = self.data_displayed + shift
        self._bounding_box[:, self.dims_displayed] = (
            self._bounding_box[:, self.dims_displayed] + shift
        )
        self._clean_cache()

    def scale(self, scale, center=None) -> None:
        """Performs a scaling on the shape

        Parameters
        ----------
        scale : float, list
            scalar or list specifying rescaling of shape.
        center : list
            length 2 list specifying coordinate of center of scaling.
        """
        if isinstance(scale, list | np.ndarray):
            transform = np.array([[scale[0], 0], [0, scale[1]]])
        else:
            transform = np.array([[scale, 0], [0, scale]])
        if center is None:
            self.transform(transform)
        else:
            center = np.array(center)
            self.shift(-center)
            self.transform(transform)
            self.shift(center)

    def rotate(self, angle, center=None) -> None:
        """Performs a rotation on the shape

        Parameters
        ----------
        angle : float
            angle specifying rotation of shape in degrees. CCW is positive.
        center : list
            length 2 list specifying coordinate of fixed point of the rotation.
        """
        theta = np.radians(angle)
        transform = np.array(
            [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]
        )
        if center is None:
            self.transform(transform)
        else:
            center = np.array(center)
            self.shift(-center)
            self.transform(transform)
            self.shift(center)

    def flip(self, axis, center=None) -> None:
        """Performs a flip on the shape, either horizontal or vertical.

        Parameters
        ----------
        axis : int
            integer specifying axis of flip. `0` flips horizontal, `1` flips
            vertical.
        center : list
            length 2 list specifying coordinate of center of flip axes.
        """
        if axis == 0:
            transform = np.array([[1, 0], [0, -1]])
        elif axis == 1:
            transform = np.array([[-1, 0], [0, 1]])
        else:
            raise ValueError('Axis not recognized, must be one of "{{0, 1}}"')
        if center is None:
            self.transform(transform)
        else:
            center = np.array(center)
            self.shift(-center)
            self.transform(transform)
            self.shift(center)

    def to_mask(self, mask_shape=None, zoom_factor=1, offset=(0, 0)):
        """Convert the shape vertices to a boolean mask.

        Set points to `True` if they are lying inside the shape if the shape is
        filled, or if they are lying along the boundary of the shape if the
        shape is not filled. Negative points or points outside the mask_shape
        after the zoom and offset are clipped.

        The shape is drawn in the plane shown in 2D display and repeated over
        its extent in the other dimensions. The exception is a line or path
        whose vertices leave that plane: it is drawn as a line through all
        dimensions.

        Parameters
        ----------
        mask_shape : (D,) array
            Shape of mask to be generated. If non specified, takes the max of
            the vertices in the 2D display plane.
        zoom_factor : float
            Premultiplier applied to coordinates before generating mask. Used
            for generating as downsampled mask.
        offset : 2-tuple
            Offset subtracted from coordinates before multiplying by the
            zoom_factor. Used for putting negative coordinates into the mask.

        Returns
        -------
        mask : np.ndarray
            Boolean array with `True` for points inside the shape
        """
        if mask_shape is None:
            plane = self.dims_order[-2:]
            mask_shape = np.round(self.data[:, plane].max(axis=0)).astype(
                'int'
            )
        mask = np.zeros(mask_shape, dtype=bool)
        mask[self._mask_index(mask_shape, zoom_factor, offset)] = True
        return mask

    def _mask_index(self, mask_shape, zoom_factor=1, offset=(0, 0)) -> tuple:
        """Index selecting the shape's pixels in an array of mask_shape.

        Same pixels as ``to_mask``, without allocating a mask, so callers can
        write the shape straight into a labels or colors array.
        """
        # The shape is drawn in `plane`, the two dims shown in 2D display.
        # Using them whatever ndisplay is gives the same mask in 2D and 3D.
        plane = self.dims_order[-2:]
        embedded = len(mask_shape) != 2
        if not embedded:
            shape_plane = mask_shape
        elif len(mask_shape) == self.data.shape[1]:
            shape_plane = [mask_shape[d] for d in plane]
        else:
            raise ValueError(
                f'mask shape length must either be 2 or the same as the dimensionality of the shape, expected {self.data.shape[1]} got {len(mask_shape)}.'
            )

        data = (self._vertices_for_mask(plane) - offset) * zoom_factor
        to_indices = poly_to_indices if self._filled else path_to_indices
        if not embedded:
            return to_indices(shape_plane, data)

        # `others` are the remaining dims. The shape covers the range its
        # bounding box spans in each of them, which is a single slice for a
        # shape drawn in a 2D view.
        others = self.dims_order[:-2]
        others_key = self._slice_key_of(others)
        if not self._filled and (others_key[0] != others_key[1]).any():
            # A path that leaves its plane is a line through nD, not a prism.
            vertices = self.data.astype(float)
            vertices[:, plane] = data
            return path_to_indices(mask_shape, vertices)

        rows, cols = to_indices(shape_plane, data)
        index: list[slice | np.ndarray] = [slice(None)] * len(mask_shape)
        for col, dim in enumerate(others):
            index[dim] = slice(others_key[0, col], others_key[1, col] + 1)
        # the pixels drawn in `plane` go on its two dims
        index[plane[0]], index[plane[1]] = rows, cols
        return tuple(index)

    def _slice_key_of(self, dims) -> np.ndarray:
        """First and last integer index of the bounding box along dims.

        Returns a (2, len(dims)) array with one column per dim.
        """
        return np.rint(self._bounding_box[:, dims]).astype(int)

    def _vertices_for_mask(self, plane) -> np.ndarray:
        """Return the vertices used to draw the mask in plane."""
        return self.data[:, plane]

    def _clean_cache(self) -> None:
        self.__dict__.pop('_outlines', None)
        if 'dims_displayed' in self.__dict__:
            del self.__dict__['dims_displayed']
        if 'data_displayed' in self.__dict__:
            del self.__dict__['data_displayed']
