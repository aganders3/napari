from functools import partial

import numpy as np
import pytest

from napari._tests.utils import skip_local_popups, skip_on_win_ci
from napari._vispy.layers.shapes import VispyShapesLayer
from napari._vispy.utils.qt_font import FontInfo
from napari._vispy.visuals import (
    _shapes_bricks_lod as lod,
    shapes_bricks as sb,
)
from napari.components import Dims
from napari.layers import Shapes
from napari.layers.shapes._shapes_utils import point_in_outline
from napari.settings import get_settings

_SQUARE = np.array([[0, 0], [0, 10], [10, 10], [10, 0]])


def _path_data(paths, *, fill=(1, 1, 1, 1), **extra):
    n = len(paths)
    return {
        'paths': paths,
        'closed': np.ones(n, bool),
        'fill_color': np.tile(fill, (n, 1)),
        'edge_color': np.ones((n, 4)),
        'edge_width': np.ones(n),
        'z': np.zeros(n),
        'sources': paths,
        'order': np.arange(n),
        **extra,
    }


def _first_entry(brick):
    """The texel of the first entry of a brick."""
    return 2 * (int(brick[0]) + sb.MID_PAIR)


def _lists(v):
    """The (shape, inside, segments, ref) entries of every brick."""
    d, out = v._d, {}
    for bi in np.flatnonzero(v._bricks[:, 1] > 0):
        first, cnt = _first_entry(v._bricks[bi]), int(v._bricks[bi, 1])
        entries = []
        for e in range(cnt):
            ent, ref = d[first + 2 * e], d[first + 2 * e + 1]
            s0, n = first + 2 * e - int(ent[1]), int(ent[2])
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
    w._top = sb.SHAPE_TEXELS * w._cap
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
            subset = [paths[k] for k in ks]
            return _path_data(subset, fill=(1, 0, 0, 0.5), z=z[ks])

        half = n // 2
        return [
            (np.eye(4), data(range(half))),
            (oblique, data(range(half, n))),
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


def test_vertex_edits_of_a_big_shape_rebuild_only_around_them():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    r = 40 * (1 + 0.2 * np.sin(9 * t))
    big = np.c_[50 + r * np.cos(t), 50 + r * np.sin(t)]
    small = [np.array([[5.0, 5], [12, 5], [12, 12]]) + 80 * rng.random(2)]
    paths = [big] + small

    def planes():
        data = _path_data(list(paths), fill=(1, 0, 0, 0.5))
        return [(np.eye(4), data)]

    v = sb.ShapesBricksVisual()
    v.set_planes(planes())
    total = int(np.prod(v._grid['n']))
    for it in range(12):
        q = paths[0].copy()
        i = int(rng.integers(len(q)))
        if it % 4 == 1:  # insert a point
            q = np.insert(
                q, i, (q[i] + q[i - 1]) / 2 + rng.uniform(-2, 2, 2), 0
            )
        elif it % 4 == 2:  # delete one
            q = np.delete(q, i, 0)
        else:  # move one (across the start too)
            i = (0, len(q) - 1)[it % 2] if it < 4 else i
            q[i] += rng.uniform(-3, 3, 2)
        paths[0] = q
        v.set_planes(planes())
        assert v.last_edit[0] == 'incremental', it
        assert v.last_edit[1] < total / 4, it
        assert _lists(v) == _lists(_rebuilt(v, planes())), it


def test_dragged_shapes_are_drawn_offset_until_they_settle():
    rng = np.random.default_rng(2)
    t = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    big = np.c_[50 + 30 * np.cos(t), 50 + 30 * np.sin(t)]
    paths = [big] + [
        np.array([[0.0, 0], [8, 0], [8, 8]]) + rng.uniform(10, 80, 2)
        for _ in range(5)
    ]

    def planes():
        data = _path_data(list(paths), fill=(1, 0, 0, 0.5))
        return [(np.eye(4), data)]

    v = sb.ShapesBricksVisual()
    v.set_slab(None, flat_view=True)
    v.set_planes(planes())
    built = _lists(v)
    for i in range(1, 4):
        paths[0] = paths[0] + [0.5, -0.25]
        v.set_planes(planes())
        assert v.last_edit[0] == 'move'
        # (the bricks stay; the shape is flagged and offset)
        assert _lists(v) == built
        assert v._d[1, 0] == 1.0
        np.testing.assert_allclose(
            v.shared_program['u_move'], [0.5 * i, -0.25 * i, 0, 1]
        )
    v._settle()
    assert v._move is None
    assert v._d[1, 0] == 0.0
    assert v.shared_program['u_move'][3] == 0.0
    assert _lists(v) == _lists(_rebuilt(v, planes()))
    # an edit that is not a translation ends a drag (rebuilt where dragged)
    paths[0] = paths[0] + [1.0, 1.0]
    v.set_planes(planes())
    assert v.last_edit[0] == 'move'
    paths[0] = paths[0].copy()
    paths[0][0] += [2.0, 0.0]
    v.set_planes(planes())
    assert v.last_edit[0] != 'move'
    assert v._move is None
    assert _lists(v) == _lists(_rebuilt(v, planes()))


@pytest.mark.parametrize(
    ('renderer', 'ndisplay', 'bricks'),
    [('bricks', 3, 1), ('bricks', 2, 1), ('mesh', 3, 0), ('mesh', 2, 0)],
)
def test_bricks_are_used_with_the_bricks_renderer(renderer, ndisplay, bricks):
    get_settings().experimental.shapes_renderer = renderer
    layer = Shapes([np.c_[np.full(4, z), _SQUARE] for z in (0, 5)])
    layer._slice_dims(Dims(ndim=3, ndisplay=ndisplay))
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    node = vispy_layer.node
    assert (node.shape_bricks.n_shapes > 0) == bool(bricks)
    assert node.shape_faces.visible != bool(bricks)


def _pixel(viewer, screenshot, row, col, z=0):
    """The color of a screenshot at data coordinates of the first layer."""
    canvas = viewer.window._qt_viewer.canvas
    node = canvas.layer_to_visual[viewer.layers[0]].node
    pos = node.get_transform('visual', 'canvas').map([col, row, z])
    c, r = pos[:2] / pos[3]
    scale = screenshot.shape[0] / canvas.size[0]
    return screenshot[int(r * scale), int(c * scale), :3]


def _crossing_squares():
    """A square in the plane z = 50, and one in x = 50 (z, y, x)."""
    a = np.array([[50, 20, 20], [50, 20, 80], [50, 80, 80], [50, 80, 20]])
    b = np.array([[20, 20, 50], [20, 80, 50], [80, 80, 50], [80, 20, 50]])
    return Shapes([a, b], shape_type='polygon')


@pytest.mark.parametrize(
    ('point', 'margin', 'slab', 'n_shapes'),
    [
        (60, 0, (59.5, 60.5), 1),
        (50, 0, (49.5, 50.5), 2),
        (57, 2, (55, 59), 1),
        (53, 2, (51, 55), 2),
    ],
)
def test_2d_view_cuts_shapes_near_the_slice(point, margin, slab, n_shapes):
    """With bricks, a 2D view of nD shapes draws those in the slab, or within
    one thickness of a thick one (in 3D: the depth is the dim not
    displayed), cut to the slab."""
    get_settings().experimental.shapes_renderer = 'bricks'
    layer = _crossing_squares()
    dims = Dims(ndim=3, ndisplay=2, range=((0, 100, 1),) * 3)
    dims.point = (point, 0, 0)
    dims.margin_left = (margin, 0, 0)
    dims.margin_right = (margin, 0, 0)
    layer._slice_dims(dims)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    bricks = vispy_layer.node.shape_bricks
    # (the square at z = 50: near enough the slab, or not; the other one
    # crosses it)
    assert bricks.n_shapes == n_shapes
    lo, hi, fade = bricks._slab
    assert (lo, hi) == slab
    assert (fade > 0) == (margin > 0)


def test_2d_view_moves_a_thick_slab_within_its_window():
    """A thick slab's slices within the window (one thickness
    around the first one) only move the slab; past it, the window moves (and
    the shapes in it are rebuilt). A thin slab has none."""
    get_settings().experimental.shapes_renderer = 'bricks'
    layer = _crossing_squares()
    dims = Dims(ndim=3, ndisplay=2, range=((0, 100, 1),) * 3)
    dims.point = (60, 0, 0)
    dims.margin_left = (2, 0, 0)
    dims.margin_right = (2, 0, 0)
    layer._slice_dims(dims)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    bricks = vispy_layer.node.shape_bricks
    pad = 4
    calls = []
    set_planes = bricks.set_planes
    bricks.set_planes = lambda planes: (calls.append(1), set_planes(planes))
    for z in (60 + pad, 60 - pad):
        dims.point = (z, 0, 0)
        layer._slice_dims(dims)
        assert not calls
        assert bricks._slab[:2] == (z - 2, z + 2)
    dims.point = (53, 0, 0)
    layer._slice_dims(dims)
    assert len(calls) == 1
    assert bricks.n_shapes == 2
    dims.margin_left = (0, 0, 0)
    dims.margin_right = (0, 0, 0)
    # (thin, in the window: the slab moves; past it, every slice rebuilds)
    for z, n_calls in ((54, 1), (60, 2), (61, 3)):
        dims.point = (z, 0, 0)
        layer._slice_dims(dims)
        assert len(calls) == n_calls
    assert bricks._flat_view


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
    mesh = edges.mesh_data
    pos = mesh.get_vertices()
    # The stroke retains its data width and its clipped centerline.
    np.testing.assert_allclose([pos[:, 0].min(), pos[:, 0].max()], [9, 11])
    expected = [point - 1, point + 1] if margin == 0 else piece
    np.testing.assert_allclose([pos[:, 1].min(), pos[:, 1].max()], expected)
    alpha = mesh.get_vertex_colors()[:, 3]
    assert (alpha.min() < 1) == (margin > 0)


def test_inside_matches_testing_every_edge():
    """(the even-odd test of the reference points, with each edge tested
    only against the points level with it)"""
    rng = np.random.default_rng(1)
    n_s = 30
    paths = [
        np.round(rng.uniform(0, 20, (int(rng.integers(3, 40)), 2)))
        for _ in range(n_s)
    ]
    closed = rng.random(n_s) > 0.2
    lengths = np.array([len(q) for q in paths])
    verts = np.concatenate(paths)
    first = np.cumsum(lengths) - lengths
    nxt = np.arange(1, len(verts) + 1)
    nxt[first + lengths - 1] = first
    es = np.repeat(np.arange(n_s), lengths)
    a, b = verts, verts[nxt]
    # (points on the same grid as the vertices: many level with them)
    ps = rng.integers(0, n_s, 2000)
    p = np.round(rng.uniform(-2, 22, (2000, 2)) * 2) / 2
    expected = [
        closed[i] and point_in_outline(q, a[es == i], b[es == i])
        for q, i in zip(p, ps, strict=True)
    ]
    np.testing.assert_array_equal(
        sb._inside(p, ps, a, b, es, closed), expected
    )


def test_segments_are_sorted_by_distance_from_the_reference_point():
    """(the shader stops at the first segment too far to matter)"""
    rng = np.random.default_rng(2)
    paths = [
        c + rng.uniform(2, 8) * np.c_[np.cos(t), np.sin(t)]
        for c, t in zip(
            rng.uniform(0, 60, (40, 2)),
            np.sort(rng.uniform(0, 2 * np.pi, (40, 30)), axis=1),
            strict=True,
        )
    ]
    n = len(paths)
    sh = {
        'o': np.zeros((n, 3)),
        'ux': np.tile([1.0, 0, 0], (n, 1)),
        'uy': np.tile([0, 1.0, 0], (n, 1)),
        'closed': np.ones(n, bool),
        'hw': np.full(n, 0.5),
        'paths': paths,
    }
    v3 = np.c_[np.concatenate(paths), np.zeros(30 * n)]
    grid = sb.make_grid(v3, sh['hw'], stack=(2, np.zeros(n)))
    out = sb.build_bricks(sh, grid)
    first, cnt = out['ent'][3], out['ent'][4]
    assert (cnt > 1).sum() > 10
    segs = out['segs'].astype(np.float64)
    dist = sb.point_segment_distance(np.zeros(2), segs[:, :2], segs[:, 2:])
    for f, c in zip(first, cnt, strict=True):
        assert np.all(np.diff(dist[f : f + c]) >= 0)


def test_edge_bricks_finds_every_brick_an_edge_meets():
    """(the runs of bricks along rows match testing every brick)"""
    rng = np.random.default_rng(4)
    a = rng.uniform(0, 20, (60, 3))
    b = a + rng.normal(0, 6, (60, 3))
    b[:10, 2] = a[:10, 2]  # (in a plane normal to an axis)
    b[10:15] = a[10:15]  # (points)
    grow = rng.uniform(0, 1.5, (60, 3))
    g0, size = np.array([-5.0, -4.0, -6.0]), np.array([2.0, 1.5, 3.0])
    lo, hi = np.array([1, 0, 2]), np.array([12, 18, 8])
    item, ijk = sb._edge_bricks(a, b, grow, g0, size, lo, hi, 0)
    got = set(zip(item.tolist(), map(tuple, ijk.tolist()), strict=True))
    assert len(got) == len(item)
    t = np.linspace(0, 1, 2001)[:, None]
    expected = set()
    for i in range(len(a)):
        pts = a[i] + t * (b[i] - a[i])
        for c in np.ndindex(*(hi - lo + 1)):
            c = lo + np.array(c)
            box0 = g0 + c * size - grow[i]
            box1 = g0 + (c + 1) * size + grow[i]
            if np.any(np.all((pts >= box0) & (pts <= box1), axis=1)):
                expected.add((i, tuple(c.tolist())))
    # (all those the edge meets; others only within rounding of the box)
    assert expected <= got
    assert len(got - expected) <= 0.01 * len(got)


def test_bricks_are_built_once_when_sized_down(monkeypatch):
    """The texel estimate avoids trial builds on oversized grids."""
    rng = np.random.default_rng(5)
    n = 2000
    paths = list(rng.uniform(0, 100, (n, 6, 2)))
    planes = [(np.eye(4), _path_data(paths))]
    calls = []
    build = sb.build_bricks

    def counted(shapes, grid, rect=None):
        out = build(shapes, grid, rect)
        calls.append((len(shapes['paths']), len(out['segs'])))
        return out

    monkeypatch.setattr(sb, '_PER_THREAD', 10**9)  # one build, not slabs
    monkeypatch.setattr(sb, 'build_bricks', counted)
    v = sb.ShapesBricksVisual()
    v.set_planes(planes)
    unlimited = calls[-1][1]
    calls.clear()
    monkeypatch.setattr(sb, '_MAX_TEXELS', 2 * unlimited)
    v = sb.ShapesBricksVisual()
    v.set_planes(planes)
    assert [c for c in calls if c[0] == n] == [calls[-1]]
    assert calls[-1][1] < unlimited


def _ordered_lists(v):
    """Each brick's entries: (shape, ref, its segments), wherever stored."""
    d, out = v._d, []
    for brick in v._bricks:
        entries = []
        for i in range(int(brick[1])):
            at = _first_entry(brick) + 2 * i
            (shape, back, cnt, _), ref = d[at], d[at + 1]
            segs = d[at - int(back) : at - int(back) + int(cnt)]
            entries.append((shape, *ref[:3], *segs.ravel()))
        out.append(entries)
    return out


def test_bricks_built_in_threads_match_one_build(monkeypatch):
    rng = np.random.default_rng(6)
    n = 300
    paths = list(rng.uniform(0, 100, (n, 6, 2)))
    shapes = _path_data(paths)
    built = []
    for per_thread in (10**9, 1):
        monkeypatch.setattr(sb, '_PER_THREAD', per_thread)
        monkeypatch.setattr(sb, '_THREADS', 4)
        v = sb.ShapesBricksVisual()
        v.set_planes([(np.eye(4), shapes)])
        built.append(_ordered_lists(v))
    assert built[0] == built[1]


def test_2d_and_3d_views_share_the_bricks():
    """Once all the shapes are built (for a 3D view), 2D views draw from the
    same bricks: switching views, or moving the slice, rebuilds nothing."""
    get_settings().experimental.shapes_renderer = 'bricks'
    layer = _crossing_squares()
    dims = Dims(ndim=3, ndisplay=2, range=((0, 100, 1),) * 3)
    dims.point = (60, 0, 0)
    layer._slice_dims(dims)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    bricks = vispy_layer.node.shape_bricks
    assert bricks.n_shapes == 1
    dims.ndisplay = 3
    layer._slice_dims(dims)
    assert bricks.n_shapes == 2
    assert bricks._slab is None
    calls = []
    set_planes = bricks.set_planes
    bricks.set_planes = lambda planes: (calls.append(1), set_planes(planes))
    for ndisplay, z in ((2, 60), (2, 20), (3, 20), (2, 90)):
        dims.ndisplay = ndisplay
        dims.point = (z, 0, 0)
        layer._slice_dims(dims)
        assert (bricks._slab is None) == (ndisplay == 3)
    assert not calls
    assert bricks.n_shapes == 2


def test_stack_bricks_list_their_planes_sorted():
    """A stack: a brick lists the shapes of its planes (not its neighbours'
    beyond the half width and the stack margin), in both viewing orders."""
    get_settings().experimental.shapes_renderer = 'bricks'
    t = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    ring = np.c_[30 + 20 * np.cos(t), 30 + 20 * np.sin(t)]
    data = [np.c_[np.full(10, z), ring + z] for z in range(12) for _ in (0, 1)]
    layer = Shapes(data, shape_type='polygon', edge_width=0.4)
    dims = Dims(
        ndim=3, ndisplay=3, range=((0, 12, 1), (0, 100, 1), (0, 100, 1))
    )
    layer._slice_dims(dims)
    bricks = VispyShapesLayer(layer, font_info=FontInfo()).node.shape_bricks
    grid = bricks._grid
    k = grid['stack']
    assert k is not None
    reach = 0.5 * grid['b'][k] + 0.2 + grid['kmargin'] + 1e-6
    d, n = bricks._d, grid['n']
    for bi in np.flatnonzero(bricks._bricks[:, 1] > 0):
        first = _first_entry(bricks._bricks[bi])
        cnt = int(bricks._bricks[bi, 1])
        ent = d[first : first + 2 * cnt : 2]
        off, shape = ent[:, 3], np.abs(ent[:, 0]) - 1
        assert np.all(np.abs(off) <= reach)
        order = np.lexsort((-shape, off))
        np.testing.assert_array_equal(order, np.arange(cnt))
        mirror = d[first + 1 : first + 2 * cnt : 2, 3].astype(int)
        reverse = (np.arange(cnt) + mirror)[::-1]
        np.testing.assert_array_equal(reverse, np.lexsort((-shape, -off)))
        ijk = (bi % n[0], (bi // n[0]) % n[1], bi // (n[0] * n[1]))
        center = grid['g0'][k] + (ijk[k] + 0.5) * grid['b'][k]
        z = bricks._sh['o'][shape.astype(int), k]
        assert np.allclose(z - center, off, atol=1e-4)


def test_stack_edit_can_invalidate_exact_alignment():
    path = np.array([[0.0, 0.0], [10, 0], [0, 10]])
    data = _path_data([path])
    visual = sb.ShapesBricksVisual()
    plane = np.eye(4)
    visual.set_planes([(plane, data)])
    assert visual._grid['exact_stack']

    # Slight tilts still use the stack grid, but cannot use its exact
    # plane-depth order.
    angle = 1e-3
    plane[1:3, 1:3] = [
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)],
    ]
    visual.set_planes([(plane, data)])
    assert visual._grid['stack'] == 2
    assert not visual._grid['exact_stack']


@skip_on_win_ci
@skip_local_popups
@pytest.mark.parametrize('renderer', ['mesh', 'bricks'])
def test_shapes_fill_edge_and_order(make_napari_viewer, renderer):
    """Faces, edges and overlapping shapes are drawn in z order, with
    either renderer (switched to after the layer is drawn)."""
    viewer = make_napari_viewer(show=True)
    viewer.add_shapes(
        [
            np.array([[0, 0], [0, 100], [100, 100], [100, 0]]),
            np.array([[50, 50], [50, 150], [150, 150], [150, 50]]),
        ],
        shape_type='rectangle',
        face_color=['red', 'lime'],
        edge_color='blue',
        edge_width=10,
        opacity=1,
    )
    viewer.reset_view()
    viewer.screenshot(canvas_only=True, flash=False)
    get_settings().experimental.shapes_renderer = renderer
    screenshot = viewer.screenshot(canvas_only=True, flash=False)

    color_at = partial(_pixel, viewer, screenshot)
    np.testing.assert_array_equal(color_at(25, 25), [255, 0, 0])
    # the second shape is on top where they overlap
    np.testing.assert_array_equal(color_at(75, 75), [0, 255, 0])
    np.testing.assert_array_equal(color_at(125, 125), [0, 255, 0])
    np.testing.assert_array_equal(color_at(0, 25), [0, 0, 255])
    np.testing.assert_array_equal(color_at(-25, -25), [0, 0, 0])


@skip_on_win_ci
@skip_local_popups
@pytest.mark.parametrize('renderer', ['mesh', 'bricks'])
def test_shapes_cut_by_the_slice(make_napari_viewer, renderer):
    """In a 2D view of 3D shapes, bricks draw the cut of a shape across the
    slice: a square standing edge-on (in the plane x = 50) is a line at the
    slice z = 60. Meshes only draw shapes in the slice (none here)."""
    get_settings().experimental.shapes_renderer = renderer
    viewer = make_napari_viewer(show=True)
    viewer.add_shapes(
        _crossing_squares().data,
        shape_type='polygon',
        face_color=['red', 'blue'],
        edge_width=0,
        opacity=1,
    )
    viewer.dims.set_point(0, 60)
    viewer.reset_view()
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    pixel = partial(_pixel, viewer, screenshot)
    # (along the cut, at any row of the square; nothing beside it)
    on_line = np.array([pixel(row, 50) for row in (30, 50, 70)])
    beside = np.array([pixel(row, 40) for row in (30, 50, 70)])
    np.testing.assert_array_equal(beside, 0)
    if renderer == 'bricks':
        assert np.all(on_line[:, 2] > 100)
        assert np.all(on_line[:, 0] == 0)
    else:
        np.testing.assert_array_equal(on_line, 0)


@skip_on_win_ci
@skip_local_popups
@pytest.mark.parametrize(('offset', 'pixel'), [(1e4, 1e-5), (1e6, 1e-3)])
def test_shapes_precision_far_from_origin(make_napari_viewer, offset, pixel):
    """Shapes far from the origin stay exact when zoomed in a lot (bricks
    renderer).

    Each pixel is compared with the polygon (its float32 vertices, as stored
    by the layer) mapped through the view transform in float64.
    """
    from matplotlib.path import Path
    from scipy.ndimage import binary_dilation

    # (the mesh renderer is not exact there)
    get_settings().experimental.shapes_renderer = 'bricks'
    viewer = make_napari_viewer(show=True)
    canvas = viewer.window._qt_viewer.canvas
    canvas.size = (200, 200)
    corner = np.float64(np.float32(offset + 0.5))
    size = max(100 * pixel, 4 * float(np.spacing(np.float32(offset))))
    tri = corner + size * np.array([[0, 0], [1, 0.37], [0.2, 1]])
    layer = viewer.add_shapes(
        [tri.astype(np.float32)],
        shape_type='polygon',
        face_color='white',
        edge_width=0,
        opacity=1,
    )
    node = canvas.layer_to_visual[layer].node
    target = layer.data[0][0] + 0.3 * (layer.data[0][1] - layer.data[0][0])
    viewer.camera.zoom = 1 / pixel
    viewer.camera.center = tuple(target)
    # the camera lands near (not exactly at) its center: correct it from the
    # actual transform, so that the edge is in view
    for _ in range(3):
        viewer.screenshot(canvas_only=True, flash=False)
        to_visual = node.transforms.get_transform('framebuffer', 'visual')
        w, h = canvas._scene_canvas.physical_size
        c = to_visual.map([[w / 2, h / 2, 0, 1]])[0]
        actual = (c[:2] / c[3])[::-1]
        center = np.array(viewer.camera.center[-2:]) + target - actual
        viewer.camera.center = tuple(center)

    drawn = viewer.screenshot(canvas_only=True, flash=False)[..., 0] > 127
    h, w = drawn.shape
    to_visual = node.transforms.get_transform('framebuffer', 'visual')
    rows, cols = np.mgrid[0:h, 0:w]
    fb = np.column_stack(
        [
            cols.ravel() + 0.5,
            h - (rows.ravel() + 0.5),
            np.zeros(h * w),
            np.ones(h * w),
        ]
    )
    xy = to_visual.map(fb)
    xy = xy[:, :2] / xy[:, 3:4]
    verts = layer.data[0].astype(np.float64)[:, ::-1]
    truth = Path(verts).contains_points(xy).reshape(h, w)
    # the edge is in view
    assert 0.01 < truth.mean() < 0.99
    # (1 pixel around the edge is anti-aliased)
    edge = binary_dilation(truth) & binary_dilation(~truth)
    np.testing.assert_array_equal(drawn[~edge], truth[~edge])


def test_shapes_are_drawn_once_data_is_added():
    get_settings().experimental.shapes_renderer = 'bricks'
    layer = Shapes()
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())

    assert vispy_layer.node.shape_bricks.n_shapes == 0

    layer.add(_SQUARE)
    assert vispy_layer.node.shape_bricks.n_shapes == 1

    layer.data = []
    assert vispy_layer.node.shape_bricks.n_shapes == 0


def test_3d_shapes_are_drawn_in_their_planes():
    """Planar shapes are drawn in bricks (in any planes); the others as
    lines."""
    get_settings().experimental.shapes_renderer = 'bricks'
    square_z0 = np.pad(_SQUARE, ((0, 0), (1, 0)))
    square_z5 = np.pad(_SQUARE, ((0, 0), (1, 0)), constant_values=5)
    tilted = np.array([[0, 0, 0], [5, 10, 0], [5, 10, 10], [0, 0, 10]])
    not_planar = np.array([[0, 0, 0], [5, 10, 0], [0, 10, 10], [5, 0, 10]])
    layer = Shapes([square_z0, square_z5, tilted, not_planar])
    layer._slice_dims(Dims(ndim=3, ndisplay=3))
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())

    assert vispy_layer.node.shape_bricks.n_shapes == 3
    assert vispy_layer.node.shape_edges.visible


def test_layers_edited_while_hidden_are_redrawn():
    """(also if the slice moved: not only the slab of the cached bricks)"""
    get_settings().experimental.shapes_renderer = 'bricks'
    layer = _crossing_squares()
    dims = Dims(ndim=3, ndisplay=3, range=((0, 100, 1),) * 3)
    layer._slice_dims(dims)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    bricks = vispy_layer.node.shape_bricks
    dims.ndisplay = 2
    dims.point = (50, 0, 0)
    layer._slice_dims(dims)
    assert bricks.n_shapes == 2
    layer.visible = False
    layer.data = layer.data[:1]
    dims.point = (52, 0, 0)
    layer._slice_dims(dims)
    layer.visible = True
    assert bricks.n_shapes == 1


@skip_on_win_ci
@skip_local_popups
@pytest.mark.parametrize('shape_type', ['path', 'polygon'])
def test_outlines_that_double_back_are_drawn(make_napari_viewer, shape_type):
    get_settings().experimental.shapes_renderer = 'bricks'
    viewer = make_napari_viewer(show=True)
    viewer.add_shapes(
        [np.array([[0, 0], [0, 50], [0, 100], [0, 50], [0, 0]])],
        shape_type=shape_type,
        edge_color='red',
        edge_width=10,
        opacity=1,
    )
    viewer.reset_view()
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    np.testing.assert_array_equal(
        _pixel(viewer, screenshot, 0, 75), [255, 0, 0]
    )


@skip_on_win_ci
@skip_local_popups
@pytest.mark.parametrize('wall', [False, True])
@pytest.mark.parametrize('ndisplay', [2, 3])
def test_shapes_in_a_plane_are_drawn_in_order(
    make_napari_viewer, ndisplay, wall
):
    """A line below a square, and one above it, in the plane z = 5 (and a
    shape in another plane, or none)."""
    get_settings().experimental.shapes_renderer = 'bricks'
    viewer = make_napari_viewer(show=True)
    shapes = [
        [[5, 30, 0], [5, 30, 100]],
        [[5, 10, 10], [5, 10, 90], [5, 90, 90], [5, 90, 10]],
        [[5, 70, 0], [5, 70, 100]],
        [[0, 120, 0], [0, 120, 100], [9, 120, 100], [9, 120, 0]],
    ][: 3 + wall]
    viewer.add_shapes(
        [np.array(s) for s in shapes],
        shape_type=['line', 'polygon', 'line', 'polygon'][: 3 + wall],
        face_color='blue',
        edge_color=['red', 'blue', 'lime', 'blue'][: 3 + wall],
        edge_width=8,
        opacity=1,
    )
    viewer.dims.set_point(0, 5)
    # (the switch to 3D is drawn from the bricks of the 2D view)
    viewer.dims.ndisplay = ndisplay
    viewer.reset_view()
    if ndisplay == 3:
        viewer.camera.set_view_direction((1, 0.4, 0.2), (0, -1, 0))
    screenshot = viewer.screenshot(canvas_only=True, flash=False)
    color_at = partial(_pixel, viewer, screenshot, z=5)
    np.testing.assert_array_equal(color_at(30, 50), [0, 0, 255])
    np.testing.assert_array_equal(color_at(70, 50), [0, 255, 0])


@skip_on_win_ci
@skip_local_popups
@pytest.mark.parametrize('renderer', ['mesh', 'bricks'])
def test_clipping_planes_cut_shapes(make_napari_viewer, renderer):
    """The side of a plane that its normal points to is kept, where the
    shape is (not the box around the bricks)."""
    get_settings().experimental.shapes_renderer = renderer
    viewer = make_napari_viewer(show=True, ndisplay=3)
    layer = viewer.add_shapes(
        [np.insert(_SQUARE * 10, 0, z, axis=1) for z in (0, 40)],
        shape_type='polygon',
        face_color=['red', 'blue'],
        edge_width=0,
        opacity=1,
    )
    viewer.reset_view()
    viewer.camera.set_view_direction((1, 0.7, 0.4), (0, -1, 0))

    def drawn():
        screenshot = viewer.screenshot(canvas_only=True, flash=False)
        return [
            tuple(_pixel(viewer, screenshot, 80, col) > 0) for col in (45, 55)
        ]

    red = (True, False, False)
    assert drawn() == [red, red]
    plane = {'position': (0, 50, 50), 'normal': (0, 0, 1), 'enabled': True}
    layer.experimental_clipping_planes = [plane]
    assert drawn()[1] == red
    assert drawn()[0] != red
    layer.experimental_clipping_planes = [
        plane,
        {**plane, 'normal': (0, 0, -1), 'position': (0, 50, 52)},
    ]
    assert red not in drawn()
    layer.experimental_clipping_planes = []
    assert drawn() == [red, red]


@pytest.mark.parametrize('shape_type', ['rectangle', 'ellipse'])
@pytest.mark.parametrize(
    ('renderer', 'slices'), [('bricks', [2, 3]), ('mesh', [2])]
)
def test_shapes_halfway_between_slices(renderer, slices, shape_type):
    """With bricks, they are drawn, and can be selected, in both."""
    get_settings().experimental.shapes_renderer = renderer
    layer = Shapes(
        [np.insert(_SQUARE.astype(float), 0, 2.5, axis=1)],
        shape_type=shape_type,
    )
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    dims = Dims(ndim=3, ndisplay=2, range=((0, 10, 1),) * 3)
    drawn, picked, in_view = [], [], []
    for z in range(1, 5):
        dims.point = (z, 0, 0)
        layer._slice_dims(dims)
        node = vispy_layer.node
        if node.shape_faces.visible or node.shape_bricks.n_shapes:
            drawn.append(z)
        if layer.get_value((z, 5, 5), world=True)[0] == 0:
            picked.append(z)
        if 0 in layer._view_indices:
            in_view.append(z)
    assert drawn == picked == in_view == slices


@skip_on_win_ci
@skip_local_popups
def test_shapes_at_the_ends_of_the_slice_are_drawn(make_napari_viewer):
    """(the plane of the shape is exactly at an end of the clipped ray)"""
    get_settings().experimental.shapes_renderer = 'bricks'
    viewer = make_napari_viewer(show=True)
    viewer.window._qt_viewer.canvas.size = (200, 200)
    layer = viewer.add_shapes(
        [np.insert(_SQUARE.astype(float), 0, z, axis=1) for z in (0, 10)],
        shape_type='polygon',
        face_color='red',
        edge_color='blue',
        edge_width=2,
        opacity=1,
    )
    # (3.5: the ends of the slice are rounded, relative to the view)
    for z in (0.5, 2.5, 3.5, 28.5):
        layer.data = [np.insert(_SQUARE.astype(float), 0, z, axis=1)]
        viewer.dims.range = ((0, 30, 1), (0, 10, 1), (0, 10, 1))
        for point in (z - 0.5, z + 0.5):
            viewer.dims.set_point(0, point)
            assert viewer.dims.point[0] == point
            viewer.camera.center = (0, 5, 5)
            viewer.camera.zoom = 10
            image = viewer.screenshot(canvas_only=True, flash=False)
            h, w = image.shape[:2]
            assert tuple(image[h // 2, w // 2, :3]) == (255, 0, 0)
            assert image[..., 2].max() == 255


@skip_on_win_ci
@skip_local_popups
@pytest.mark.parametrize(
    'corners',
    [
        [[10, 50], [50, 90], [90, 50], [50, 10]],
        [[15, 15], [85, 85], [85, 15], [15, 85]],
    ],
    ids=['diamond', 'crossing'],
)
def test_edges_through_brick_centers(make_napari_viewer, corners):
    """The fill is right in bricks whose center is exactly on an edge."""
    from matplotlib.path import Path
    from scipy.ndimage import binary_dilation

    get_settings().experimental.shapes_renderer = 'bricks'
    viewer = make_napari_viewer(show=True)
    viewer.window._qt_viewer.canvas.size = (200, 200)
    corners = np.array(corners, dtype=float)
    layer = viewer.add_shapes(
        [corners], shape_type='polygon', face_color='white', edge_width=0
    )
    layer.opacity = 1
    viewer.camera.center = (50, 50)
    viewer.camera.zoom = 2
    drawn = viewer.screenshot(canvas_only=True, flash=False)[..., 0] > 127
    node = viewer.window._qt_viewer.canvas.layer_to_visual[layer].node
    to_visual = node.transforms.get_transform('framebuffer', 'visual')
    h, w = drawn.shape
    rows, cols = np.mgrid[0:h, 0:w]
    fb = np.stack([cols + 0.5, h - (rows + 0.5), 0 * rows, 1 + 0 * rows], -1)
    xy = to_visual.map(fb.reshape(-1, 4).astype(float))
    xy = xy[:, :2] / xy[:, 3:4]
    outline = np.vstack([corners, corners[:1]])[:, ::-1]
    truth = Path(outline).contains_points(xy).reshape(h, w)
    # (1 pixel around the edge is anti-aliased)
    edge = binary_dilation(truth) & binary_dilation(~truth)
    np.testing.assert_array_equal(drawn[~edge], truth[~edge])


@skip_on_win_ci
@skip_local_popups
@pytest.mark.parametrize('far', [sb._FAR, 64], ids=['one group', 'groups'])
def test_long_lists_are_read_exactly(make_napari_viewer, monkeypatch, far):
    """(past 2**24, float32 only has the even numbers)"""
    get_settings().experimental.shapes_renderer = 'bricks'
    viewer = make_napari_viewer(show=True)
    viewer.window._qt_viewer.canvas.size = (200, 200)
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    circle = 50 + 40 * np.column_stack([np.sin(t), np.cos(t)])
    layer = viewer.add_shapes(
        [circle],
        shape_type='polygon',
        face_color='red',
        edge_color='blue',
        edge_width=2,
    )
    before = viewer.screenshot(canvas_only=True, flash=False)
    canvas = viewer.window._qt_viewer.canvas
    v = canvas.layer_to_visual[layer].node.shape_bricks
    # the same lists again, further on
    monkeypatch.setattr(sb, '_FAR', far)
    rows = (1 << 24) // sb._TEX_WIDTH + 2
    data = np.zeros((rows * sb._TEX_WIDTH, 4), np.float32)
    data[: len(v._d)] = v._d
    v._d, v._top = data, (1 << 24) + 1
    lists = sb.build_bricks(sb._subset(v._sh, np.arange(1)), v._grid)
    rect = (np.zeros(3, np.int64), v._grid['n'] - 1)
    assert v._append(lists, rect, upload=False)
    v._tex = v._new_texture('data', 'tex', data.reshape(rows, -1, 4))
    v._tex_bricks.set_data(sb._rows(v._bricks))
    after = viewer.screenshot(canvas_only=True, flash=False)
    assert len(np.unique(before[..., :3].reshape(-1, 3), axis=0)) > 2
    np.testing.assert_array_equal(after, before)


def test_flat_bricks_list_only_edges_near_them():
    """(across the plane, not the thinnest axis; as many as estimated)"""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    circle = np.column_stack([np.sin(t), np.cos(t)])
    paths = [c + 2 * circle for c in rng.uniform(0, 300, (3000, 2))]
    sh = sb._gather([(np.eye(4), _path_data(paths))])
    v3 = sb._aabb(sh, np.arange(len(paths)))[1]
    grid = sb.make_grid(v3, sh['hw'], stack=sb._stack(sh))
    b = grid['b']
    assert grid['n'][2] == 1
    assert b[2] > b[0]  # (thicker than wide)
    out = sb.build_bricks(sh, grid)
    texels = len(out['segs']) + 2 * len(out['ent'][0])
    estimate = sb._estimate_texels(sh, sb._outlines(sh), grid)
    assert estimate == pytest.approx(texels, rel=0.1)
    # (the reference point is close to the center of the brick)
    far = sb.point_segment_distance(
        np.zeros(2), out['segs'][:, :2], out['segs'][:, 2:]
    )
    reach = 0.5 + grid['margin'] + 0.52 * b[:2]
    assert far.max() <= np.hypot(*reach)
    assert grid['margin'] <= max(0.25 * b[0], 1.0)


def test_tilted_shapes_are_listed_only_where_their_plane_reaches():
    """... with the plane's normal, to skip it before reading the shape."""
    rng = np.random.default_rng(6)
    n = 200
    axes = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0]
    sh = {
        'o': rng.uniform(0, 100, (n, 3)),
        'ux': axes[:, 0],
        'uy': axes[:, 1],
        'closed': np.ones(n, bool),
        'hw': np.full(n, 0.5),
        'paths': [_SQUARE.astype(float)] * n,
    }
    normals = np.cross(sh['ux'], sh['uy'])
    v3 = sb._to_3d(sh, np.repeat(np.arange(n), 4), np.tile(_SQUARE, (n, 1)))
    grid = sb.make_grid(v3, sh['hw'])
    brick, shape, inside, *_ = sb.build_bricks(sh, grid)['ent']
    assert inside.any()
    center = grid['g0'] + (sb._brick_ijk(brick, grid['n']) + 0.5) * grid['b']
    half = 0.5 * grid['b'] + 0.5 + grid['margin']
    off = np.abs(((center - sh['o'][shape]) * normals[shape]).sum(1))
    assert np.all(off <= np.abs(normals[shape]) @ half + 1e-9)

    x, y = sb._octahedral(normals).T
    z = 1 - np.abs(x) - np.abs(y)
    t = np.maximum(-z, 0)
    decoded = np.c_[x - np.copysign(t, x), y - np.copysign(t, y), z]
    decoded /= np.linalg.norm(decoded, axis=1, keepdims=True)
    np.testing.assert_allclose(decoded, normals, atol=1e-12)


def test_wide_strokes_get_wide_bricks():
    """(else each edge is in the lists of many bricks)"""
    rng = np.random.default_rng(7)
    points = np.c_[rng.uniform(0, 1000, (100_000, 2)), np.zeros(100_000)]

    def width(hw):
        stack = (2, np.zeros(1))
        return sb.make_grid(points, np.array([hw]), stack=stack)['b'][0]

    assert width(0.1) < 9
    assert width(2.0) == pytest.approx(9)
    # (at most as wide as in a sparse layer)
    assert width(100.0) == pytest.approx(1000 / sb._BRICKS, rel=0.01)


def test_threads_share_crowded_layers(monkeypatch):
    """(most points in a small part of the layer: about as many each)"""
    monkeypatch.setattr(sb, '_THREADS', 4)
    monkeypatch.setattr(sb, '_PER_THREAD', 1000)
    rng = np.random.default_rng(0)
    at = np.vstack(
        [rng.uniform(0, 300, (100, 2)), rng.uniform(40, 80, (1900, 2))]
    )
    sh = sb._gather(
        [(np.eye(4), _path_data([p + 0.05 * _SQUARE for p in at]))]
    )
    sh['aabb'], v3 = sb._aabb(sh, np.arange(len(at)))
    grid = sb.make_grid(v3, sh['hw'], stack=sb._stack(sh))
    chunks = sb._build_all(sh, grid, v3)
    assert len(chunks) == 4
    segments = [len(out['segs']) for out, _ in chunks]
    assert max(segments) < 2 * np.mean(segments)


def test_ellipses_between_slices_keep_their_plane():
    """(their bounding box is rounded: it does not tell the plane)"""
    get_settings().experimental.shapes_renderer = 'bricks'
    flat = np.insert(_SQUARE.astype(float), 0, 2.4, axis=1)
    tilted = np.insert(_SQUARE.astype(float), 0, [0.1, 0.1, 0.4, 0.4], axis=1)
    layer = Shapes([flat, tilted], shape_type='ellipse')
    layer._slice_dims(Dims(ndim=3, ndisplay=3))
    bricks = VispyShapesLayer(layer, font_info=FontInfo()).node.shape_bricks
    normal = np.abs(np.cross(bricks._sh['ux'], bricks._sh['uy'])[:, 2])
    order = np.argsort(normal)
    np.testing.assert_allclose(bricks._sh['o'][order[1], 2], 2.4, atol=1e-6)
    assert normal[order[0]] < 1 - 1e-4


def test_renderer_switches_live():
    """Changing the setting redraws existing layers with the other
    renderer, and only the mesh renderer triangulates."""
    layer = Shapes([_SQUARE, _SQUARE + 20], shape_type='polygon')
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    node = vispy_layer.node
    assert node.shape_faces.visible
    assert node.shape_bricks.n_shapes == 0
    assert len(layer._data_view._mesh.vertices) > 0

    get_settings().experimental.shapes_renderer = 'bricks'
    assert not node.shape_faces.visible
    assert node.shape_bricks.n_shapes == 2
    assert len(layer._data_view._mesh.vertices) == 0
    assert all(len(s._face_vertices) == 0 for s in layer._data_view.shapes)
    # (picking does not need the meshes)
    assert layer._data_view.inside([5, 5]) == 0

    layer.add(_SQUARE + 40, shape_type='polygon')
    assert node.shape_bricks.n_shapes == 3

    get_settings().experimental.shapes_renderer = 'mesh'
    assert node.shape_faces.visible
    assert node.shape_bricks.n_shapes == 0
    assert len(layer._data_view._mesh.displayed_triangles) > 0


@pytest.mark.parametrize('planes', ['stack', 'oblique'])
def test_averages_follow_edits(planes):
    """The averages after an edit and a recolor are those of a full build."""
    rng = np.random.default_rng(0)
    n = 60
    ux, uy = np.tile([1.0, 0, 0], (n, 1)), np.tile([0, 1.0, 0], (n, 1))
    if planes == 'oblique':
        uy[::2] = [0, 0.6, 0.8]

    def shapes(paths, fill):
        return {
            'o': np.zeros((n, 3)),
            'ux': ux,
            'uy': uy,
            'closed': np.ones(n, bool),
            'hw': np.full(n, 0.2),
            'fill': fill,
            'edge': np.tile(np.float32([1, 1, 1, 0.5]), (n, 1)),
            'paths': paths,
            'sources': paths,
        }

    square = np.array([[0, 0], [9, 0], [9, 9], [0, 9]], float)
    paths = [square + c for c in rng.uniform(0, 90, (n, 2))]
    fill = rng.uniform(size=(n, 4)).astype(np.float32)
    visual = sb.ShapesBricksVisual()
    visual._full(shapes(paths, fill))

    paths = [*paths[:5], paths[5] + 2, *paths[6:]]
    fill = fill.copy()
    fill[9] = (1, 0, 0, 1)
    assert visual._try_incremental(shapes(paths, fill))
    fill = fill.copy()
    fill[20] = (0, 1, 0, 1)
    assert visual._try_incremental(shapes(paths, fill))
    full = shapes(paths, fill)
    full['aabb'] = sb._aabb(full, np.arange(n))[0]
    out = sb.build_bricks(full, visual._grid)
    at, values = lod.brick_averages(
        out['cover'], full['fill'], full['edge'], full['hw']
    )
    expected = np.zeros_like(visual._leaves).reshape(-1, 7)
    expected[at] = values
    np.testing.assert_allclose(
        visual._leaves.reshape(-1, 7), expected, atol=1e-5
    )


def test_averages_match_areas():
    """A half covered brick, in a square with a square hole."""
    outer = np.array([[0, 0], [90, 0], [90, 90], [0, 90], [0, 0]], float)
    hole = np.array([[30, 30], [30, 60], [60, 60], [60, 30], [30, 30]], float)
    sh = {
        'o': np.zeros((1, 3)),
        'ux': np.array([[1.0, 0, 0]]),
        'uy': np.array([[0, 1.0, 0]]),
        'closed': np.ones(1, bool),
        'hw': np.zeros(1),
        'fill': np.float32([[1, 0, 0, 1]]),
        'edge': np.zeros((1, 4), np.float32),
        'paths': [np.vstack([outer, hole])],
    }
    _, v3 = sb._aabb(sh, [0])
    grid = sb.make_grid(v3, sh['hw'], stack=sb._stack(sh))
    out = sb.build_bricks(sh, grid)
    at, values = lod.brick_averages(
        out['cover'], sh['fill'], sh['edge'], sh['hw']
    )
    area = values[:, 6].sum() * np.prod(grid['b'][:2])
    np.testing.assert_allclose(area, 90**2 - 30**2, rtol=0.02)
    # the same all the way up (the last node is the whole grid)
    leaves = np.zeros((*grid['n'][::-1], 7), np.float32)
    leaves.reshape(-1, 7)[at] = values
    top = lod.pyramid(leaves)[-1]
    assert top[1, 2] * np.prod((grid['n'] * grid['b'])[:2]) == pytest.approx(
        area, rel=1e-3
    )
    np.testing.assert_allclose(top[0, :3], (1, 0, 0), atol=1e-5)


def test_bulk_edits_keep_the_lists():
    """Deleting shapes, and changing all the widths or colors, does not list
    the edges again, and gives the averages of a full build."""
    get_settings().experimental.shapes_renderer = 'bricks'
    rng = np.random.default_rng(0)
    paths = [_SQUARE[:, ::-1] + c for c in rng.uniform(0, 400, (200, 2))]
    colors = rng.uniform(0.2, 1, (200, 4))
    layer = Shapes(
        paths, shape_type='polygon', edge_width=0.5, face_color=colors
    )
    vispy_layer = VispyShapesLayer(layer, FontInfo())
    v = vispy_layer.node.shape_bricks

    def check(n, dead, atol=1e-5):
        assert v.last_edit[0] == 'incremental'
        assert v.n_shapes == n
        alpha = v._shape_table()[: n + dead, 1, 1:3]
        assert np.sum(np.all(alpha == 0, axis=1)) == dead
        averages = v._leaves.copy()
        v._covers = None
        v._average(v._covers)
        np.testing.assert_allclose(v._leaves, averages, atol=atol)
        # (a wider stroke reaches more bricks: about the same area in all)
        np.testing.assert_allclose(
            v._leaves[..., 3].sum(), averages[..., 3].sum(), rtol=0.01
        )

    layer.selected_data = {3, 50}
    layer.remove_selected()
    check(198, 2)
    layer.edge_width = [1.0] * 198
    layer.refresh()
    check(198, 2, atol=0.1)
    layer.face_color = colors[:198][::-1]
    check(198, 2)
    # (a shape added after a deletion is on top)
    layer.add(paths[3] + 1, shape_type='polygon', edge_width=1)
    check(199, 2)
    assert not v._dead[-1]
    assert v._sh['sources'][-1] is layer._data_view.shapes[-1]._edge_path
    # most of them deleted: the lists are built again
    layer.selected_data = set(range(150))
    layer.remove_selected()
    assert v.last_edit[0] == 'full'
    assert v.n_shapes == 49
