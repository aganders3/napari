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
    i, j, _, count = tiles['cells']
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
    i, j, first, count = tiles['cells']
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
    i, j, first, count = tiles['cells']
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
