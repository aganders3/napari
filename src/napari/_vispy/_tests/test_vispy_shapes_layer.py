import numpy as np
import pytest

from napari._vispy.layers.shapes import VispyShapesLayer
from napari._vispy.utils.qt_font import FontInfo
from napari.components import Dims
from napari.layers import Shapes
from napari.settings import get_settings

SQUARE = np.array([[0, 0], [0, 10], [10, 10], [10, 0]])


@pytest.fixture
def tiles_renderer():
    get_settings().experimental.shapes_renderer = 'tiles'


@pytest.mark.usefixtures('tiles_renderer')
def test_shapes_are_drawn_once_data_is_added():
    layer = Shapes()
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())

    assert vispy_layer.node.shape_tiles.n_shapes == 0

    layer.add(SQUARE)
    assert vispy_layer.node.shape_tiles.n_shapes == 1

    layer.data = []
    assert vispy_layer.node.shape_tiles.n_shapes == 0


@pytest.mark.usefixtures('tiles_renderer')
def test_only_the_shapes_of_the_slice_are_drawn():
    shape = np.pad(SQUARE, ((0, 0), (1, 0)))
    layer = Shapes(shape)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())

    assert vispy_layer.node.shape_tiles.n_shapes == 1

    layer._slice_dims(Dims(ndim=3, point=(1, 0, 0)))
    assert vispy_layer.node.shape_tiles.n_shapes == 0

    layer._slice_dims(Dims(ndim=3, point=(0, 0, 0)))
    assert vispy_layer.node.shape_tiles.n_shapes == 1


@pytest.mark.usefixtures('tiles_renderer')
def test_3d_shapes_are_drawn_in_their_planes():
    """Planar shapes are drawn in stacks of parallel planes (one draw each);
    the others as lines."""
    square_z0 = np.pad(SQUARE, ((0, 0), (1, 0)))
    square_z5 = np.pad(SQUARE, ((0, 0), (1, 0)), constant_values=5)
    tilted = np.array([[0, 0, 0], [5, 10, 0], [5, 10, 10], [0, 0, 10]])
    not_planar = np.array([[0, 0, 0], [5, 10, 0], [0, 10, 10], [5, 0, 10]])
    data = [square_z0, square_z5, tilted, not_planar]
    layer = Shapes(data)
    layer._slice_dims(Dims(ndim=3, ndisplay=3))
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())

    sets = vispy_layer.node.shape_tiles._sets
    # the two squares (parallel planes) and the tilted shape
    assert sorted(len(t._closed) for _, t in sets.values()) == [1, 2]
    assert vispy_layer.node.shape_tiles.n_shapes == 3
    assert vispy_layer.node.shape_edges.visible
    drawn = []
    for key, (matrix, tiles) in sets.items():
        assert key is not None
        # each outline at its offset (z) in the planes, back to 3D (x, y, z)
        for k in range(len(tiles._closed)):
            verts, _ = tiles._geom.shape(k)
            assert verts.shape[1] == 2
            local = np.column_stack([verts, np.full(len(verts), tiles._z[k])])
            drawn.append(local @ matrix[:3, :3].T + matrix[:3, 3])
    # (napari: (z, y, x); the plane normals are rounded)
    for shape in layer._data_view.shapes[:3]:
        path = shape._edge_path[:, ::-1]
        assert any(
            d.shape == path.shape and np.allclose(d, path, atol=1e-4)
            for d in drawn
        )


def test_renderer_switches_live():
    """Changing the setting redraws existing layers with the other
    renderer, and only the mesh renderer triangulates."""
    layer = Shapes([SQUARE, SQUARE + 20], shape_type='polygon')
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    node = vispy_layer.node
    assert node.shape_faces.visible
    assert node.shape_tiles.n_shapes == 0
    assert len(layer._data_view._mesh.vertices) > 0

    get_settings().experimental.shapes_renderer = 'tiles'
    assert not node.shape_faces.visible
    assert node.shape_tiles.n_shapes == 2
    assert len(layer._data_view._mesh.vertices) == 0
    assert all(len(s._face_vertices) == 0 for s in layer._data_view.shapes)
    # (picking does not need the meshes)
    assert layer._data_view.inside([5, 5]) == 0

    layer.add(SQUARE + 40, shape_type='polygon')
    assert node.shape_tiles.n_shapes == 3

    get_settings().experimental.shapes_renderer = 'mesh'
    assert node.shape_faces.visible
    assert node.shape_tiles.n_shapes == 0
    assert len(layer._data_view._mesh.displayed_triangles) > 0


def test_empty_shape_faces_are_hidden_until_data_is_added():
    layer = Shapes()
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())

    assert not vispy_layer.node.shape_faces.visible

    layer.add(SQUARE)
    assert vispy_layer.node.shape_faces.visible

    layer.data = []
    assert not vispy_layer.node.shape_faces.visible


def test_shape_faces_are_hidden_only_while_the_slice_is_empty():
    shape = np.pad(SQUARE, ((0, 0), (1, 0)))
    layer = Shapes(shape)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())

    assert vispy_layer.node.shape_faces.visible

    layer._slice_dims(Dims(ndim=3, point=(1, 0, 0)))
    assert not vispy_layer.node.shape_faces.visible

    layer._slice_dims(Dims(ndim=3, point=(0, 0, 0)))
    assert vispy_layer.node.shape_faces.visible


def test_shape_highlights_are_hidden_until_a_shape_is_selected():
    layer = Shapes(SQUARE)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    highlight_nodes = (
        vispy_layer.node.shape_highlights,
        vispy_layer.node.highlight_lines,
        vispy_layer.node.highlight_vertices,
    )

    assert [node.visible for node in highlight_nodes] == [False, False, False]

    layer.mode = 'select'
    layer.selected_data = {0}
    assert [node.visible for node in highlight_nodes] == [True, True, True]

    layer.selected_data = set()
    assert [node.visible for node in highlight_nodes] == [False, False, False]


def test_shape_text_is_hidden_when_no_text_is_visible():
    layer = Shapes(text={'string': {'constant': 'label'}})
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    text_node = vispy_layer._get_text_node()

    assert not text_node.visible

    layer.add(SQUARE)
    assert text_node.visible

    layer.text.visible = False
    assert not text_node.visible


def test_remove_selected_with_derived_text():
    """See https://github.com/napari/napari/issues/3504"""
    np.random.seed(0)
    shapes = np.random.rand(3, 4, 2)
    properties = {'class': np.array(['A', 'B', 'C'])}
    layer = Shapes(shapes, properties=properties, text='class')
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    text_node = vispy_layer._get_text_node()
    np.testing.assert_array_equal(text_node.text, ['A', 'B', 'C'])

    layer.selected_data = {1}
    layer.remove_selected()

    np.testing.assert_array_equal(text_node.text, ['A', 'C'])


def test_change_text_updates_node_string():
    np.random.seed(0)
    shapes = np.random.rand(3, 4, 2)
    properties = {
        'class': np.array(['A', 'B', 'C']),
        'name': np.array(['D', 'E', 'F']),
    }
    layer = Shapes(shapes, properties=properties, text='class')
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    text_node = vispy_layer._get_text_node()
    np.testing.assert_array_equal(text_node.text, properties['class'])

    layer.text = 'name'

    np.testing.assert_array_equal(text_node.text, properties['name'])


def test_change_text_color_updates_node_color():
    np.random.seed(0)
    shapes = np.random.rand(3, 4, 2)
    properties = {'class': np.array(['A', 'B', 'C'])}
    text = {'string': 'class', 'color': [1, 0, 0]}
    layer = Shapes(shapes, properties=properties, text=text)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    text_node = vispy_layer._get_text_node()
    np.testing.assert_array_equal(text_node.color.rgb, [[1, 0, 0]])

    layer.text.color = [0, 0, 1]

    np.testing.assert_array_equal(text_node.color.rgb, [[0, 0, 1]])


def test_change_properties_updates_node_strings():
    np.random.seed(0)
    shapes = np.random.rand(3, 4, 2)
    properties = {'class': np.array(['A', 'B', 'C'])}
    layer = Shapes(shapes, properties=properties, text='class')
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    text_node = vispy_layer._get_text_node()
    np.testing.assert_array_equal(text_node.text, ['A', 'B', 'C'])

    layer.properties = {'class': np.array(['D', 'E', 'F'])}

    np.testing.assert_array_equal(text_node.text, ['D', 'E', 'F'])


def test_update_property_value_then_refresh_text_updates_node_strings():
    np.random.seed(0)
    shapes = np.random.rand(3, 4, 2)
    properties = {'class': np.array(['A', 'B', 'C'])}
    layer = Shapes(shapes, properties=properties, text='class')
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    text_node = vispy_layer._get_text_node()
    np.testing.assert_array_equal(text_node.text, ['A', 'B', 'C'])

    layer.properties['class'][1] = 'D'
    layer.refresh_text()

    np.testing.assert_array_equal(text_node.text, ['A', 'D', 'C'])


def test_text_with_non_empty_constant_string():
    np.random.seed(0)
    shapes = np.random.rand(3, 4, 2)
    layer = Shapes(shapes, text={'string': {'constant': 'a'}})

    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())

    text_node = vispy_layer._get_text_node()
    # Vispy cannot broadcast a constant string and assert_array_equal
    # automatically broadcasts, so explicitly check length.
    assert len(text_node.text) == 3
    np.testing.assert_array_equal(text_node.text, ['a', 'a', 'a'])

    # Ensure we do position calculation for constants.
    # See https://github.com/napari/napari/issues/5378
    expected_position = np.mean(shapes, axis=1)
    # We want row, column coordinates so drop 3rd dimension and flip.
    actual_position = text_node.pos[:, 1::-1]
    np.testing.assert_allclose(actual_position, expected_position)
