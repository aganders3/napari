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
                    tuple(ref[:2].round(4)),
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
    w._grid, w._sh, w._anchor, w._cap = v._grid, sh, v._anchor, v._cap
    w._top = 5 * w._cap
    w._d = np.zeros((len(v._d) * 4, 4), np.float32)
    w._bricks = np.zeros_like(v._bricks)
    w._write_shapes(ks, upload=False)
    w._append(out, (np.zeros(3, np.int64), v._grid['n'] - 1), upload=False)
    return w


def test_incremental_edits_match_a_full_build():
    rng = np.random.default_rng(0)

    def blob(c, r=8, m=7):
        t = np.sort(rng.uniform(0, 2 * np.pi, m))
        return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]

    n = 40
    paths = [blob(rng.uniform(10, 90, 2)) for _ in range(n)]
    z = rng.integers(0, 40, n).astype(float)
    ang = 0.6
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
    kinds = []
    for it in range(20):
        k = int(rng.integers(n))
        paths[k] = paths[k] + rng.uniform(-3, 3, 2)
        if it % 5 == 0:
            z[k] = float(rng.integers(0, 40))
        v.set_planes(planes())
        kinds.append(v.last_edit[0])
        assert _lists(v) == _lists(_rebuilt(v, planes())), it
    assert kinds.count('incremental') > len(kinds) // 2


@pytest.mark.parametrize(
    ('renderer', 'ndisplay', 'bricks'),
    [('bricks', 3, 1), ('bricks', 2, 0), ('tiles', 3, 0)],
)
def test_bricks_are_used_in_3d_with_the_bricks_renderer(
    renderer, ndisplay, bricks
):
    get_settings().experimental.shapes_renderer = renderer
    square = np.array([[0, 0], [0, 10], [10, 10], [10, 0]])
    layer = Shapes([np.c_[np.full(4, z), square] for z in (0, 5)])
    layer._slice_dims(Dims(ndim=3, ndisplay=ndisplay))
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    node = vispy_layer.node
    assert (node.shape_bricks.n_shapes > 0) == bool(bricks)
    assert (node.shape_tiles.n_shapes > 0) != bool(bricks)
