import numpy as np
import pytest

from napari._vispy.layers import shapes as shapes_layer_module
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
    w._top = sb._ROW * w._cap
    w._d = np.zeros((len(v._d) * 4, 4), np.float32)
    w._bricks = np.zeros_like(v._bricks)
    w._write_shapes(ks, upload=False)
    w._append(out, (np.zeros(3, np.int64), v._grid['n'] - 1), upload=False)
    return w


@pytest.fixture
def ray_march(monkeypatch):
    """Exercise brick construction even for shapes that fit the quad path."""
    monkeypatch.setattr(sb, '_DIRECT_MAX_SEG', 0)


def test_direct_edit_updates_segments_and_invalidates_fallback():
    paths = [
        np.array([[0.0, 0], [2, 0], [0, 2]]),
        np.array([[3.0, 3], [5, 3], [3, 5]]),
    ]
    data = {
        'paths': paths,
        'sources': paths,
        'closed': np.ones(2, bool),
        'fill_color': np.ones((2, 4)),
        'edge_color': np.ones((2, 4)),
        'edge_width': np.ones(2),
    }
    planes = [(None, np.eye(4), data)]
    visual = sb.ShapesBricksVisual()
    visual.set_planes(planes)
    assert visual._grid is None
    direct = visual._direct
    visual._ensure_bricks()
    old_bricks = visual._bricks

    paths[0] = paths[0].copy()
    paths[0][1, 0] = 3
    visual.set_planes(planes)
    assert visual._direct is direct
    assert visual.last_edit == ('direct', 1)
    assert visual._bricks_dirty
    fresh = sb._direct_build(sb._gather(planes), 2, direct['base_pt'])
    for key in ('box', 'org', 'seg', 'tex_arr'):
        np.testing.assert_array_equal(direct[key], fresh[key])

    visual._ensure_bricks()
    assert visual._bricks is not old_bricks
    assert _lists(visual) == _lists(_rebuilt(visual, planes))

    visual.set_slab(flat_view=True)
    paths[0] = paths[0] + [0.5, -0.25]
    visual.set_planes(planes)
    assert visual.last_edit == ('move', 0)
    assert direct['seg'][0, 3] == 1
    visual._settle()
    assert visual.last_edit == ('direct', 1)
    assert direct['seg'][0, 3] == 0


@pytest.mark.parametrize(
    'tilt', [0.6, 0.0, None], ids=['oblique', 'stack', 'flat']
)
def test_incremental_edits_match_a_full_build(tilt, ray_march):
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


def test_vertex_edits_of_a_big_shape_rebuild_only_around_them():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    r = 40 * (1 + 0.2 * np.sin(9 * t))
    big = np.c_[50 + r * np.cos(t), 50 + r * np.sin(t)]
    small = [np.array([[5.0, 5], [12, 5], [12, 12]]) + 80 * rng.random(2)]
    paths = [big] + small

    def planes():
        k = len(paths)
        return [
            (
                'a',
                np.eye(4),
                {
                    'paths': list(paths),
                    'closed': np.ones(k, bool),
                    'fill_color': np.tile([1, 0, 0, 0.5], (k, 1)),
                    'edge_color': np.ones((k, 4)),
                    'edge_width': np.full(k, 1.0),
                    'sources': list(paths),
                    'z': np.zeros(k),
                },
            )
        ]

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


def test_dragged_shapes_are_drawn_offset_until_they_settle(ray_march):
    rng = np.random.default_rng(2)
    t = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    big = np.c_[50 + 30 * np.cos(t), 50 + 30 * np.sin(t)]
    paths = [big] + [
        np.array([[0.0, 0], [8, 0], [8, 8]]) + rng.uniform(10, 80, 2)
        for _ in range(5)
    ]

    def planes():
        k = len(paths)
        return [
            (
                None,
                np.eye(4),
                {
                    'paths': list(paths),
                    'closed': np.ones(k, bool),
                    'fill_color': np.tile([1, 0, 0, 0.5], (k, 1)),
                    'edge_color': np.ones((k, 4)),
                    'edge_width': np.full(k, 1.0),
                    'sources': list(paths),
                },
            )
        ]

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
    _SLAB_PAD of its thickness of a thick one (in 3D: the depth is the dim not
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
    axis, lo, hi, fade = bricks._slab
    np.testing.assert_allclose(axis, [0, 0, 1])
    assert (lo, hi) == slab
    assert (fade > 0) == (margin > 0)


def test_2d_view_moves_a_thick_slab_within_its_window():
    """A thick slab's slices within the window (_SLAB_PAD of its thickness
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
    pad = shapes_layer_module._SLAB_PAD * 4
    calls = []
    set_planes = bricks.set_planes
    bricks.set_planes = lambda planes: (calls.append(1), set_planes(planes))
    for z in (60 + pad, 60 - pad):
        dims.point = (z, 0, 0)
        layer._slice_dims(dims)
        assert not calls
        assert bricks._slab[1:3] == (z - 2, z + 2)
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
    pos = edges._pos[:, :2]
    if margin == 0:
        # (as long as the edge is wide)
        np.testing.assert_allclose(pos, [[10, point - 1], [10, point + 1]])
    else:
        np.testing.assert_allclose(pos, [[10, piece[0]], [10, piece[1]]])
    assert (edges._color[:, 3].min() < 1) == (margin > 0)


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
    expected = np.zeros(len(p), bool)
    for i in range(len(p)):
        if not closed[ps[i]]:
            continue
        m = es == ps[i]
        ay, by_ = a[m, 1], b[m, 1]
        cross = (ay > p[i, 1]) != (by_ > p[i, 1])
        with np.errstate(divide='ignore', invalid='ignore'):
            x = a[m, 0] + (p[i, 1] - ay) * (b[m, 0] - a[m, 0]) / (by_ - ay)
        expected[i] = bool((cross & (x > p[i, 0])).sum() & 1)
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
    grid = sb.make_grid(v3, sh['hw'], stack=(2, np.zeros(n)), n_edges=len(v3))
    out = sb.build_bricks(sh, grid)
    first, cnt = out['ent'][3], out['ent'][4]
    assert (cnt > 1).sum() > 10
    dist = sb._seg_dist0(out['segs'])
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


def test_bricks_are_built_once_when_sized_down(monkeypatch, ray_march):
    """(the brick size is chosen from a sample of the shapes)"""
    rng = np.random.default_rng(5)
    n = 2000
    paths = list(rng.uniform(0, 100, (n, 6, 2)))
    planes = [
        (
            0,
            np.eye(4),
            {
                'paths': paths,
                'closed': np.ones(n, bool),
                'fill_color': np.ones((n, 4)),
                'edge_color': np.ones((n, 4)),
                'edge_width': np.ones(n),
            },
        )
    ]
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
    for off, cnt, _, _ in v._bricks:
        ents = d[int(off) : int(off) + 2 * int(cnt)].reshape(-1, 2, 4)
        out.append(
            [
                (
                    e[0, 0],
                    *e[1, :3],
                    *d[int(e[0, 1]) : int(e[0, 1] + e[0, 2])].ravel(),
                )
                for e in ents
            ]
        )
    return out


def test_bricks_built_in_threads_match_one_build(monkeypatch, ray_march):
    rng = np.random.default_rng(6)
    n = 300
    paths = list(rng.uniform(0, 100, (n, 6, 2)))
    shapes = {
        'paths': paths,
        'closed': np.ones(n, bool),
        'fill_color': np.ones((n, 4)),
        'edge_color': np.ones((n, 4)),
        'edge_width': np.ones(n),
    }
    built = []
    for per_thread in (10**9, 1):
        monkeypatch.setattr(sb, '_PER_THREAD', per_thread)
        monkeypatch.setattr(sb, '_THREADS', 4)
        v = sb.ShapesBricksVisual()
        v.set_planes([(0, np.eye(4), shapes)])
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


def test_stack_bricks_list_their_planes_sorted(ray_march):
    """A stack: a brick lists the shapes of its planes (not its neighbours'
    beyond the half width and the stack margin), by plane then by shape."""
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
        first, cnt = int(bricks._bricks[bi, 0]), int(bricks._bricks[bi, 1])
        ent = d[first : first + 2 * cnt : 2]
        off, shape = ent[:, 3], np.abs(ent[:, 0]) - 1
        assert np.all(np.abs(off) <= reach)
        order = np.lexsort((shape, off))
        assert np.array_equal(order, np.arange(cnt))
        ijk = (bi % n[0], (bi // n[0]) % n[1], bi // (n[0] * n[1]))
        center = grid['g0'][k] + (ijk[k] + 0.5) * grid['b'][k]
        z = bricks._sh['o'][shape.astype(int), k]
        assert np.allclose(z - center, off, atol=1e-4)
