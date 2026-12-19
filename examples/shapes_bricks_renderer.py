"""
Shapes bricks renderer
======================

Compare the experimental ``bricks`` renderer for Shapes layers with the
default ``mesh`` renderer.

Each layer shows one difference, in its own grid cell:

* **Oblique faces**: filled polygons in tilted planes. Meshes only draw
  the faces of polygons in planes along the axes; bricks fill any plane.
* **Crossing, translucent**: translucent polygons that cross each other.
  Bricks blend each pixel in depth order, so the result is right from any
  angle. Meshes draw whole triangles in one order.
* **Coplanar overlap**: overlapping shapes and their edges in one plane.
  In 3D, meshes z-fight there; bricks draw them in the layer's order.
* **Thick slice**: a stack of polygons and two helices through z. In a 2D
  view, meshes only draw the shapes that are entirely in the slice.
  Bricks cut every shape to the slab of the slice (set its thickness
  below): bands for tilted shapes, lines for shapes seen edge-on, and
  dots or dashes where paths cross it, faded away from the slice.

The text overlay shows the GPU memory of each layer: the buffers and
textures of its visuals, for the current renderer. For small layers like
these, bricks use more memory than meshes (their textures are allocated in
rows of 4096 texels, with room for edits); with many shapes they use less.

Use the controls to switch renderer and to set the thickness of the
slice, and toggle 2D/3D with the button at the bottom left. The renderer
is a napari setting (Preferences > Experimental); it is restored when the
viewer is closed.

.. tags:: experimental, visualization-nD
"""

import numpy as np
from magicgui import magicgui
from qtpy.QtCore import QTimer
from vispy import gloo

import napari
from napari.settings import get_settings

rng = np.random.default_rng(0)
CENTER = np.array([50.0, 50.0, 50.0])


def rotate(points, axis, degrees):
    """Rotate (z, y, x) points about an axis through the center."""
    t = np.deg2rad(degrees)
    c, s = np.cos(t), np.sin(t)
    i, j = [k for k in range(3) if k != axis]
    m = np.eye(3)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return (np.asarray(points, float) - CENTER) @ m.T + CENTER


def in_plane(points_yx, z=50.0):
    """(y, x) points in the plane z."""
    points_yx = np.asarray(points_yx, float)
    return np.column_stack([np.full(len(points_yx), z), points_yx])


def star(n=5, outer=35.0, inner=15.0):
    t = np.arange(2 * n) * np.pi / n
    r = np.where(np.arange(2 * n) % 2, inner, outer)
    return np.column_stack([50 + r * np.sin(t), 50 + r * np.cos(t)])


def regular(n, r, center=(50, 50)):
    t = np.arange(n) * 2 * np.pi / n
    return np.column_stack(
        [center[0] + r * np.sin(t), center[1] + r * np.cos(t)]
    )


def box(y0, x0, y1, x1):
    """The corners of a rectangle (or of the box of an ellipse)."""
    return np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], float)


def square(half=30.0):
    return np.array(
        [
            [50 - half, 50 - half],
            [50 - half, 50 + half],
            [50 + half, 50 + half],
            [50 + half, 50 - half],
        ]
    )


previous_renderer = get_settings().experimental.shapes_renderer
get_settings().experimental.shapes_renderer = 'bricks'

viewer = napari.Viewer()

# Polygons in tilted planes
oblique = viewer.add_shapes(
    [
        rotate(in_plane(star()), axis=1, degrees=35),
        rotate(
            rotate(in_plane(regular(6, 18, (30, 70)), z=30), 2, -50), 1, 20
        ),
        rotate(in_plane(regular(3, 20, (72, 30)), z=70), axis=2, degrees=60),
    ],
    shape_type='polygon',
    face_color=['orange', 'deepskyblue', 'lime'],
    edge_color='white',
    edge_width=1.5,
    name='oblique faces',
)

# Translucent polygons crossing each other
sq = in_plane(square())
crossing = viewer.add_shapes(
    [
        sq,
        sq[:, [1, 0, 2]],  # the plane y = 50
        sq[:, [1, 2, 0]],  # the plane x = 50
        rotate(sq, axis=2, degrees=45),
    ],
    shape_type='polygon',
    face_color=[
        [1, 0, 0, 0.5],
        [0, 1, 0, 0.5],
        [0, 0.4, 1, 0.5],
        [1, 1, 0, 0.5],
    ],
    edge_color='white',
    edge_width=1,
    name='crossing, translucent',
)

# Overlapping shapes and thick edges in one plane
coplanar = viewer.add_shapes(
    [
        in_plane(box(20, 20, 60, 60)),
        in_plane(box(35, 35, 80, 80)),
        in_plane(regular(5, 25, (40, 65))),
        in_plane(box(55, 15, 90, 50)),
    ],
    shape_type=['ellipse', 'rectangle', 'polygon', 'ellipse'],
    face_color=[
        [1, 0, 1, 0.6],
        [0, 1, 1, 0.6],
        [1, 1, 0, 0.6],
        [1, 0.5, 0, 0.6],
    ],
    edge_color=['white', 'red', 'blue', 'lime'],
    edge_width=3,
    name='coplanar overlap',
)

# A stack of polygons through z, and two helices
stack = [
    in_plane(regular(6, 12, rng.uniform(25, 75, 2)), z=z)
    for z in range(4, 100, 4)
]
t = np.linspace(0, 6 * np.pi, 400)
helices = [
    np.column_stack(
        [t / t[-1] * 90 + 5, 50 + r * np.sin(t + p), 50 + r * np.cos(t + p)]
    )
    for r, p in ((38, 0), (25, np.pi))
]
colors = rng.choice(['red', 'lime', 'deepskyblue', 'yellow', 'magenta'], 24)
thick = viewer.add_shapes(
    stack + helices,
    shape_type=['polygon'] * len(stack) + ['path'] * 2,
    face_color=list(colors) + ['transparent'] * 2,
    edge_color=['white'] * len(stack) + ['cyan', 'orange'],
    edge_width=[0.5] * len(stack) + [2, 2],
    opacity=0.8,
    name='thick slice',
)

viewer.grid.enabled = True
viewer.dims.ndisplay = 3
viewer.camera.angles = (-15, 35, 140)
# (the slice for 2D views: through the middle of all the scenes)
viewer.dims.set_point(0, 50)
viewer.canvas.overlays.text.visible = True
viewer.canvas.overlays.text.font_size = 11


@magicgui(
    auto_call=True,
    renderer={'choices': ['bricks', 'mesh']},
    thickness={'min': 0, 'max': 50, 'label': 'slice thickness (+-)'},
)
def controls(renderer: str = 'bricks', thickness: int = 0):
    get_settings().experimental.shapes_renderer = renderer
    viewer.dims.margin_left = (thickness, 0, 0)
    viewer.dims.margin_right = (thickness, 0, 0)


viewer.window.add_dock_widget(controls, name='bricks renderer')


def _gpu_objects(visual):
    """The buffers and textures of the programs of a vispy visual."""
    found = {}
    multi = getattr(visual, 'shared_program', None)
    programs = getattr(multi, '_programs', {})
    if hasattr(programs, 'values'):
        programs = programs.values()
    for program in list(programs):
        for value in list(program._user_variables.values()):
            if isinstance(
                value, (gloo.buffer.DataBuffer, gloo.texture.BaseTexture)
            ):
                found[id(value)] = value
    return found.values()


def _nbytes(obj):
    if isinstance(obj, gloo.buffer.DataBuffer):
        return obj.nbytes
    fmt = str(getattr(obj, '_internalformat', '') or '')
    per_channel = 4 if '32' in fmt else 2 if '16' in fmt else 1
    return int(np.prod(obj.shape)) * per_channel


def gpu_bytes(layer):
    """GPU memory of the visible visuals of a layer (approximate: the
    buffers and textures uploaded for its last draw)."""
    # (private: the vispy visual of the layer)
    node = viewer.window._qt_viewer.canvas.layer_to_visual[layer].node
    return sum(
        _nbytes(obj)
        for sub in node._subvisuals
        # (visible, and not empty)
        if sub.visible and getattr(sub, 'n_shapes', 1)
        for obj in _gpu_objects(sub)
    )


def update_overlay():
    renderer = get_settings().experimental.shapes_renderer
    margin = viewer.dims.margin_left[0]
    lines = [
        f'renderer: {renderer}    '
        + (f'slice: +-{margin:g}' if margin else 'slice: thin'),
        'GPU memory:',
    ]
    total = 0
    for layer in viewer.layers:
        n = gpu_bytes(layer)
        total += n
        lines.append(f'  {layer.name}: {n / 1e6:.2f} MB')
    lines.append(f'  total: {total / 1e6:.2f} MB')
    viewer.canvas.overlays.text.text = '\n'.join(lines)


# (the GPU objects change when the canvas draws: poll them)
timer = QTimer(controls.native)
timer.timeout.connect(update_overlay)
timer.start(500)

if __name__ == '__main__':
    napari.run()
    get_settings().experimental.shapes_renderer = previous_renderer
