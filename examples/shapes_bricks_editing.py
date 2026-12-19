"""
Shapes bricks renderer: editing
===============================

Time edits of a big polygon with the experimental ``bricks`` renderer for
Shapes layers and with the default ``mesh`` renderer.

The ``mesh`` renderer triangulates the faces of polygons, and re-triangulates
a polygon when one of its vertices moves. How long that takes depends on the
triangulation backend (Preferences > Experimental): ``bermuda`` (installed
with ``napari[all]``) is fast; the others take seconds for a polygon of
tens of thousands of vertices. The ``bricks`` renderer does not triangulate:
an edit rebuilds the bricks around the edges that moved.

Press **Drag** to move one vertex (or the whole polygon) around a circle,
like a mouse drag, one step per frame. The text overlay shows the time of a
step: the edit, the updates of the layer and a redraw. Moving the whole
polygon moves every edge, so the bricks renderer rebuilds all its bricks;
meshes only move their triangles.

Changing the renderer, the backend or the number of vertices makes a new
layer. With backends other than ``bermuda``, keep the polygon small: a
step can take seconds (the drag stops after 3 slow steps). Both settings
are restored when the viewer is closed.

.. tags:: experimental, layers
"""

import time

import numpy as np
from magicgui import magicgui
from qtpy.QtCore import QTimer

import napari
from napari.settings import get_settings
from napari.utils.triangulation_backend import TriangulationBackend

settings = get_settings().experimental
previous = (settings.shapes_renderer, settings.triangulation_backend)

viewer = napari.Viewer()
state = {'layer': None, 'open': 0.0, 'times': [], 'step': 0, 'n': 0}


def wiggly(n, r=400.0, c=(500.0, 500.0)):
    """A star-like polygon of n vertices."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r * (1 + 0.15 * np.sin(37 * t) + 0.05 * np.sin(301 * t))
    return np.c_[c[0] + rr * np.sin(t), c[1] + rr * np.cos(t)]


def update_overlay():
    times = state['times']
    lines = [
        f'renderer: {settings.shapes_renderer}',
        f'triangulation: {settings.triangulation_backend}',
        f'vertices: {state["n"]:,}',
        f'open: {state["open"] * 1e3:.0f} ms',
    ]
    if times:
        lines += [
            f'step: {times[-1] * 1e3:.1f} ms',
            f'median of {len(times)}: {np.median(times) * 1e3:.1f} ms',
        ]
    viewer.canvas.overlays.text.text = '\n'.join(lines)


@magicgui(
    renderer={'choices': ['mesh', 'bricks']},
    triangulation={'choices': [b.value for b in TriangulationBackend]},
    vertices={'widget_type': 'LogSlider', 'min': 1_000, 'max': 300_000},
    auto_call=True,
)
def scene(
    renderer: str = 'bricks',
    triangulation: str = TriangulationBackend.fastest_available.value,
    vertices: int = 20_000,
):
    """Make the layer."""
    drag_timer.stop()
    settings.shapes_renderer = renderer
    settings.triangulation_backend = triangulation
    viewer.layers.clear()
    state['n'] = int(vertices)
    start = time.perf_counter()
    state['layer'] = viewer.add_shapes(
        [wiggly(state['n'])],
        shape_type='polygon',
        face_color='orange',
        edge_color='white',
        edge_width=2,
        name='polygon',
    )
    viewer.reset_view()
    canvas.native.repaint()
    state['open'] = time.perf_counter() - start
    state['times'] = []
    update_overlay()


@magicgui(edit={'choices': ['a vertex', 'the polygon']}, call_button='Drag')
def drag(edit: str = 'a vertex', steps: int = 100):
    """Drag a vertex or the polygon for a number of steps."""
    state['times'] = []
    state['step'] = 0
    state['edit'] = edit
    state['steps'] = steps
    drag_timer.start()


def drag_step():
    layer = state['layer']
    k = state['step']
    a, b = 0.2 * k, 0.2 * (k + 1)
    move = 20 * np.array([np.cos(b) - np.cos(a), np.sin(b) - np.sin(a)])
    start = time.perf_counter()
    # (what dragging with the mouse does)
    if state['edit'] == 'a vertex':
        vertices = layer._data_view.shapes[0].data.copy()
        vertices[0] += move
        layer._data_view.edit(0, vertices)
    else:
        layer._data_view.shift(0, move)
    layer.refresh()
    canvas.native.repaint()
    state['times'].append(time.perf_counter() - start)
    state['step'] += 1
    update_overlay()
    slow = sum(t > 1.0 for t in state['times'])
    if state['step'] >= state['steps'] or slow >= 3:
        drag_timer.stop()


canvas = viewer.window._qt_viewer.canvas._scene_canvas
viewer.canvas.overlays.text.visible = True
viewer.canvas.overlays.text.font_size = 12
drag_timer = QTimer(drag.native)
drag_timer.setInterval(0)
drag_timer.timeout.connect(drag_step)
viewer.window.add_dock_widget(scene, name='scene', area='right')
viewer.window.add_dock_widget(drag, name='drag', area='right')
scene()

if __name__ == '__main__':
    napari.run()
    settings.shapes_renderer, settings.triangulation_backend = previous
