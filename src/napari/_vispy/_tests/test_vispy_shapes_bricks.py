import numpy as np
import pytest

from napari._vispy.layers.shapes import VispyShapesLayer
from napari._vispy.utils.qt_font import FontInfo
from napari._vispy.visuals import shapes_bricks as sb
from napari.components import Dims
from napari.layers import Shapes
from napari.settings import get_settings


def _lists(v):
    """The (shape, inside, segments, ref) entries of every brick."""
    d, out = v._d, {}
    for bi in np.flatnonzero(v._bricks[:, 1] > 0):
        first, cnt = int(v._bricks[bi, 0]), int(v._bricks[bi, 1])
        entries = []
        for e in range(cnt):
            ent, ref = d[first + 2 * e], d[first + 2 * e + 1]
            s0, n = int(ent[1]), int(ent[2])
            segs = tuple(sorted(map(tuple, d[s0 : s0 + n].round(4))))
            entries.append(
                (
                    abs(int(ent[0])) - 1,
                    bool(ent[0] < 0),
                    segs,
                    tuple(ref[:3].round(4)),
                )
            )
        out[int(bi)] = sorted(entries)
    return out


def _rebuilt(v, planes):
    """A full build of ``planes`` in the grid of ``v``."""
    w = sb.ShapesBricksVisual()
    w.unfreeze()
    sh = sb._gather(planes)
    ks = np.arange(len(sh['paths']))
    out = sb.build_bricks(sb._subset(sh, ks), v._grid)
    w._grid, w._sh, w._cap = v._grid, sh, v._cap
    w._top = 5 * w._cap
    w._d = np.zeros((len(v._d) * 4, 4), np.float32)
    w._bricks = np.zeros_like(v._bricks)
    w._write_shapes(ks, upload=False)
    w._append(out, (np.zeros(3, np.int64), v._grid['n'] - 1), upload=False)
    return w


@pytest.mark.parametrize(
    'tilt', [0.6, 0.0, None], ids=['oblique', 'stack', 'flat']
)
def test_incremental_edits_match_a_full_build(tilt):
    """(flat: all the shapes in one plane, as in a 2D layer)"""
    rng = np.random.default_rng(0)

    def blob(c, r=8, m=7):
        t = np.sort(rng.uniform(0, 2 * np.pi, m))
        return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]

    n = 40
    paths = [blob(rng.uniform(10, 90, 2)) for _ in range(n)]
    flat = tilt is None
    z = np.zeros(n) if flat else rng.integers(0, 40, n).astype(float)
    ang = tilt or 0.0
    oblique = np.array(
        [
            [1, 0, 0, 0],
            [0, np.cos(ang), -np.sin(ang), 0],
            [0, np.sin(ang), np.cos(ang), 0],
            [0, 0, 0, 1.0],
        ]
    )

    def planes():
        def data(ks):
            return {
                'paths': [paths[k] for k in ks],
                'closed': np.ones(len(ks), bool),
                'fill_color': np.tile([1, 0, 0, 0.5], (len(ks), 1)),
                'edge_color': np.ones((len(ks), 4)),
                'edge_width': np.full(len(ks), 1.0),
                'sources': [paths[k] for k in ks],
                'z': z[ks],
            }

        half = n // 2
        return [
            ('a', np.eye(4), data(range(half))),
            ('b', oblique, data(range(half, n))),
        ]

    v = sb.ShapesBricksVisual()
    v.set_planes(planes())
    assert v.last_edit[0] == 'full'
    if flat:
        # (one brick deep)
        assert v._grid['n'][2] == 1
    kinds = []
    for it in range(20):
        k = int(rng.integers(n))
        paths[k] = paths[k] + rng.uniform(-3, 3, 2)
        if it % 5 == 0 and not flat:
            z[k] = float(rng.integers(0, 40))
        v.set_planes(planes())
        kinds.append(v.last_edit[0])
        assert _lists(v) == _lists(_rebuilt(v, planes())), it
    assert kinds.count('incremental') > len(kinds) // 2


@pytest.mark.parametrize(
    ('renderer', 'ndisplay', 'bricks'),
    [('bricks', 3, 1), ('bricks', 2, 1), ('mesh', 3, 0), ('mesh', 2, 0)],
)
def test_bricks_are_used_with_the_bricks_renderer(renderer, ndisplay, bricks):
    get_settings().experimental.shapes_renderer = renderer
    square = np.array([[0, 0], [0, 10], [10, 10], [10, 0]])
    layer = Shapes([np.c_[np.full(4, z), square] for z in (0, 5)])
    layer._slice_dims(Dims(ndim=3, ndisplay=ndisplay))
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    node = vispy_layer.node
    assert (node.shape_bricks.n_shapes > 0) == bool(bricks)
    assert node.shape_faces.visible != bool(bricks)


def _crossing_squares():
    """A square in the plane z = 50, and one in x = 50 (z, y, x)."""
    a = np.array([[50, 20, 20], [50, 20, 80], [50, 80, 80], [50, 80, 20]])
    b = np.array([[20, 20, 50], [20, 80, 50], [80, 80, 50], [80, 20, 50]])
    return Shapes([a, b], shape_type='polygon')


@pytest.mark.parametrize(
    ('point', 'margin', 'slab'),
    [(60, 0, (59.5, 60.5)), (50, 3, (47, 53))],
)
def test_2d_view_cuts_all_shapes_to_the_slice(point, margin, slab):
    """With bricks, a 2D view of nD shapes draws all of them (in 3D: the
    depth is the dim not displayed), cut to the slab of the slice."""
    get_settings().experimental.shapes_renderer = 'bricks'
    layer = _crossing_squares()
    dims = Dims(ndim=3, ndisplay=2, range=((0, 100, 1),) * 3)
    dims.point = (point, 0, 0)
    dims.margin_left = (margin, 0, 0)
    dims.margin_right = (margin, 0, 0)
    layer._slice_dims(dims)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    bricks = vispy_layer.node.shape_bricks
    # (both squares: the one at z = 50 is out of the slice at 60, the other
    # one crosses it)
    assert bricks.n_shapes == 2
    axis, lo, hi, fade = bricks._slab
    np.testing.assert_allclose(axis, [0, 0, 1])
    assert (lo, hi) == slab
    assert (fade > 0) == (margin > 0)
    assert bricks._flat_view


def test_slice_changes_do_not_rebuild_the_bricks():
    get_settings().experimental.shapes_renderer = 'bricks'
    layer = _crossing_squares()
    dims = Dims(ndim=3, ndisplay=2, range=((0, 100, 1),) * 3)
    layer._slice_dims(dims)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    bricks = vispy_layer.node.shape_bricks
    for z in (30, 50, 70):
        dims.point = (z, 0, 0)
        layer._slice_dims(dims)
        vispy_layer._on_data_change()
        assert bricks.last_edit == ('incremental', 0)
        assert bricks._slab[1:3] == (z - 0.5, z + 0.5)


@pytest.mark.parametrize(
    ('point', 'margin', 'piece'),
    [
        # a dot where the path crosses the slice
        (50, 0, (45, 50)),
        # the stretch of it in the slab (faded away from the slice)
        (30, 10, (20, 40)),
        # (not in the slab)
        (90, 0, None),
    ],
)
def test_2d_view_cuts_paths_not_in_a_plane(point, margin, piece):
    get_settings().experimental.shapes_renderer = 'bricks'
    # (z, y, x): up through z, then in z = 80 (out of the plane z = y)
    path = np.array([[10, 10, 10], [80, 80, 10], [80, 80, 50], [80, 40, 80]])
    layer = Shapes([path], shape_type='path', edge_width=2)
    dims = Dims(ndim=3, ndisplay=2, range=((0, 100, 1),) * 3)
    dims.point = (point, 0, 0)
    dims.margin_left = (margin, 0, 0)
    dims.margin_right = (margin, 0, 0)
    layer._slice_dims(dims)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    edges = vispy_layer.node.shape_edges
    assert vispy_layer.node.shape_bricks.n_shapes == 0
    assert edges.visible == (piece is not None)
    if piece is None:
        return
    # (x, y): along y, as z
    pos = edges._pos[:, :2]
    if margin == 0:
        # (as long as the edge is wide)
        np.testing.assert_allclose(pos, [[10, point - 1], [10, point + 1]])
    else:
        np.testing.assert_allclose(pos, [[10, piece[0]], [10, piece[1]]])
    assert (edges._color[:, 3].min() < 1) == (margin > 0)
