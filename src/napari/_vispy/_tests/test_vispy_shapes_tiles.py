import numpy as np
import pytest

from napari._vispy.visuals import shapes_tiles as T


def _blob(n, cx, cy, r, ccw=True):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    if not ccw:
        t = -t
    rr = r * (1 + 0.15 * np.sin(7 * t))
    return np.column_stack([cx + rr * np.cos(t), cy + rr * np.sin(t)])


def _with_hole(outer, hole):
    # a single outline that steps into the hole and back
    return np.concatenate([outer, outer[:1], hole, hole[:1]])


def _even_odd(path, pts):
    a = path
    b = np.roll(path, -1, axis=0)
    x, y = pts[:, :1], pts[:, 1:]
    crosses = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide='ignore', invalid='ignore'):
        x_cross = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (
            b[:, 1] - a[:, 1]
        )
    return (crosses & (x < x_cross)).sum(axis=1) % 2 == 1


@pytest.fixture
def scene():
    paths = [
        _with_hole(_blob(400, 50, 50, 40), _blob(80, 50, 50, 10, ccw=False)),
        np.array([[10.0, 10], [40, 10], [40, 40], [10, 40]]),
        np.array([[20.0, 20], [60, 25], [30, 70]]),
        np.column_stack(
            [np.linspace(5, 95, 200), 50 + 30 * np.sin(np.linspace(0, 6, 200))]
        ),
    ]
    closed = np.array([True, True, True, False])
    width = np.array([0.6, 1.0, 0.8, 0.4])
    return paths, closed, width


def test_inside_flags_match_even_odd_rule(scene):
    paths, closed, width = scene
    tiles = T.build_tiles(paths, closed, width / 2)
    grid = tiles['grid']
    i, j, _, count, *_ = tiles['cells']
    shape, inside = tiles['ent'][:2]
    ref = (
        grid['g0']
        + (
            np.column_stack([np.repeat(i, count), np.repeat(j, count)])
            + T._REF
        )
        * grid['s']
    )

    for k, path in enumerate(paths):
        sel = shape == k
        assert sel.any()
        if closed[k]:
            np.testing.assert_array_equal(
                inside[sel], _even_odd(path, ref[sel])
            )
        else:
            assert not inside[sel].any()


def test_cells_are_unique_and_list_the_top_shape_first(scene):
    paths, closed, width = scene
    tiles = T.build_tiles(paths, closed, width / 2)
    i, j, first, count, *_ = tiles['cells']
    n = tiles['grid']['n']
    assert len(np.unique(j * n[0] + i)) == len(i)
    shape = tiles['ent'][0]
    for f, c in zip(first, count, strict=True):
        entries = shape[f : f + c]
        # shapes are listed from the top of the z order (last drawn) down
        assert np.all(np.diff(entries) < 0)


def test_cells_reach_every_edge_point(scene):
    paths, closed, width = scene
    tiles = T.build_tiles(paths, closed, width / 2)
    grid = tiles['grid']
    i, j, first, count, *_ = tiles['cells']
    shape = tiles['ent'][0]
    owned = {}
    for ci, cj, f, c in zip(i, j, first, count, strict=True):
        for k in shape[f : f + c]:
            owned.setdefault(int(k), set()).add((int(ci), int(cj)))
    for k, path in enumerate(paths):
        cells = np.floor((path - grid['g0']) / grid['s']).astype(int)
        cells = np.clip(cells, 0, np.asarray(grid['n']) - 1)
        assert {tuple(c) for c in cells} <= owned[k]


def test_simplify_keeps_shape_endpoints():
    path = np.column_stack(
        [np.linspace(0, 100, 1000), np.sin(np.linspace(0, 3, 1000))]
    )
    verts, lengths = T.flatten([path])
    kind = T.edge_kinds(verts, lengths, np.array([False]))
    idx, new_lengths, _ = T.simplify(
        verts, lengths, np.array([False]), kind, 1.0
    )
    assert new_lengths[0] < lengths[0]
    np.testing.assert_allclose(verts[idx[0]], path[0])
    np.testing.assert_allclose(verts[idx[-1]], path[-1])


def _lists(rec):
    """{cell: (entries by plane up, entries by plane down, planes, covering
    shape)}, each entry (shape, inside, its segments, plane), of a level of
    a _TileSet."""
    d = rec['data']

    def entries(first, count):
        out = []
        for e in d[first : first + count]:
            s0, n = int(e[1]), int(e[2])
            segs = tuple(map(tuple, d[s0 : s0 + n].round(4)))
            out.append((abs(int(e[0])) - 1, bool(e[0] < 0), segs, float(e[3])))
        return out

    return {
        (int(c[0]), int(c[1])): (
            entries(int(c[2]), int(c[3])),
            entries(int(c[4]), int(c[3])),
            (float(c[5]), float(c[6])),
            int(c[7]),
        )
        for c in rec['cells']
    }


def test_stacked_planes_share_cells_and_survive_edits():
    """Parallel planes in one set: the cells list the shapes by plane (up,
    and down, the order within a plane kept), and edits (and compaction) give
    the same lists as a new build."""
    rng = np.random.default_rng(0)
    n = 40
    paths = [_blob(7, 10 + k % 5, 10, 8) for k in range(n)]
    z = np.repeat(np.arange(n // 4), 4).astype(float)
    args = {
        'closed': np.ones(n, bool),
        'fill_color': np.ones((n, 4)),
        'edge_color': np.ones((n, 4)),
        'edge_width': np.full(n, 0.5),
    }
    tiles = T._TileSet(lambda: None)
    tiles.set_data(paths, z=z, **args)
    tiles._use_level(None)
    rec = tiles._levels[None]
    for _up, _down, (zlo, zhi), _solid in _lists(rec).values():
        assert zlo <= zhi
    for up, down, (zlo, zhi), solid in _lists(rec).values():
        shapes_up = [e[0] for e in up]
        shapes_down = [e[0] for e in down]
        assert sorted(shapes_up) == sorted(shapes_down)
        assert [z[k] for k in shapes_up] == sorted(z[k] for k in shapes_up)
        assert [z[k] for k in shapes_down] == sorted(
            (z[k] for k in shapes_down), reverse=True
        )
        # (within a plane: from the top shape down, both ways)
        for zz in set(z[shapes_up]):
            same = [k for k in shapes_up if z[k] == zz]
            assert same == sorted(same, reverse=True)
            assert same == [k for k in shapes_down if z[k] == zz]
        assert (zlo, zhi) == (z[shapes_up].min(), z[shapes_up].max())
        assert [e[3] for e in up] == [z[k] for k in shapes_up]
        # (covered: one plane, inside the top shape, no edges)
        covered = zlo == zhi and up[0][1] and not up[0][2]
        assert solid == (up[0][0] if covered else -1)
    # many edits (moves, and to other planes): compacts the texture
    base = list(paths)
    compactions = []
    compact = tiles._compact
    tiles._compact = lambda *a: compactions.append(1) or compact(*a)
    for _ in range(60):
        k = int(rng.integers(n))
        paths[k] = base[k] + rng.uniform(-2, 2, 2)
        z[k] = float(rng.integers(n // 4))
        tiles.update_shapes([k], paths=[paths[k]], z=[z[k]])
    assert compactions  # (and the level was kept: edited in place)
    assert tiles._level is None
    # the same as the cells built at once (in the grid of the level)
    rec = tiles._levels[None]
    nc = rec['grid']['n']
    out = T.build_cells(
        rec['geom'],
        tiles._closed,
        rec['reach'],
        rec['grid'],
        np.arange(n),
        (0, 0, nc[0] - 1, nc[1] - 1),
        tiles._z,
    )
    segs = np.round(out['segs'], 4)
    shape, inside, s0, sn, ez = out['ent']

    def entries(first, count):
        return [
            (
                int(shape[e]),
                bool(inside[e]),
                tuple(map(tuple, segs[s0[e] : s0[e] + sn[e]])),
                float(ez[e]),
            )
            for e in range(first, first + count)
        ]

    built = {
        (int(i), int(j)): (
            entries(f, c),
            entries(r, c),
            (float(lo), float(hi)),
            int(solid),
        )
        for i, j, f, c, r, lo, hi, solid in zip(*out['cells'], strict=True)
    }
    assert _lists(rec) == built


@pytest.mark.parametrize(
    'eye', [(3.5, 4.5, None), (-2.5, 6.5, None), (12.5, -3.5, None), (0, 0, 1)]
)
def test_cells_are_drawn_back_to_front(eye):
    """Every ray (from the eye, or parallel) crosses the cells in the
    reverse of the drawing order."""
    i, j = np.meshgrid(np.arange(10), np.arange(10))
    cells = np.column_stack([i.ravel(), j.ravel()]).astype(np.float32)
    rng = np.random.default_rng(1)
    for angle in rng.uniform(0, 2 * np.pi, 200):
        d = np.array([np.cos(angle), np.sin(angle)])
        if eye[2] is None:
            view = ('eye', *np.floor(eye[:2]).astype(int).tolist())
            starts = [np.array(eye[:2])]
        else:
            view = ('dir', *np.where(d >= 0, 1, -1).tolist())
            starts = [rng.uniform(-5, 15, 2) - 20 * d for _ in range(5)]
        rank = np.empty(len(cells), int)
        rank[T._cell_order(cells, view)] = np.arange(len(cells))
        rank = dict(
            zip(map(tuple, cells.astype(int).tolist()), rank, strict=True)
        )
        for start in starts:
            pts = start + np.linspace(0, 40, 8000)[:, None] * d
            crossed = [tuple(c) for c in np.floor(pts).astype(int).tolist()]
            ranks = [rank[c] for c in dict.fromkeys(crossed) if c in rank]
            assert ranks == sorted(ranks, reverse=True)
