import sys
from importlib.metadata import EntryPoint
from types import SimpleNamespace

import pytest

from napari.settings._experimental import ExperimentalSettings
from napari.utils import rendering_backend
from napari.utils.rendering_backend import (
    ENTRY_POINT_GROUP,
    available_backends,
    load_canvas_class,
)


class FakeCanvas:
    pass


@pytest.fixture
def register(monkeypatch):
    """Replace the installed backends with the given (name, value) pairs."""

    def _register(*backends):
        eps = [EntryPoint(n, v, ENTRY_POINT_GROUP) for n, v in backends]
        monkeypatch.setattr(
            rendering_backend,
            'entry_points',
            lambda group: [ep for ep in eps if ep.group == group],
        )

    monkeypatch.setitem(
        sys.modules, 'fake_backend', SimpleNamespace(Canvas=FakeCanvas)
    )
    return _register


def test_available_backends_does_not_import(register):
    register(('Zed', 'does_not_exist:Canvas'), ('fake', 'fake_backend:Canvas'))
    assert available_backends() == ['vispy', 'fake', 'zed']


def test_vispy_is_reserved(register):
    register(('vispy', 'fake_backend:Canvas'))
    assert available_backends() == ['vispy']


def test_load_canvas_class_ignores_case(register):
    register(('Fake', 'fake_backend:Canvas'))
    assert load_canvas_class('fake') is FakeCanvas


def test_load_canvas_class_not_installed(register):
    register()
    with pytest.warns(UserWarning, match="'fake'.*not installed"):
        assert load_canvas_class('fake') is None


@pytest.mark.parametrize(
    'value', ['does_not_exist:Canvas', 'fake_backend:Missing']
)
def test_load_canvas_class_broken(register, value):
    register(('fake', value))
    with pytest.warns(UserWarning, match='could not be loaded'):
        assert load_canvas_class('fake') is None


def test_load_canvas_class_duplicate(register):
    register(('fake', 'fake_backend:Canvas'), ('fake', 'other:Canvas'))
    with pytest.warns(UserWarning, match='More than one package'):
        assert load_canvas_class('fake') is FakeCanvas


def test_setting_lists_installed_and_accepts_missing(register):
    register(('fake', 'fake_backend:Canvas'))
    schema = ExperimentalSettings.model_json_schema()
    assert schema['properties']['rendering_backend']['enum'] == [
        'vispy',
        'fake',
    ]
    settings = ExperimentalSettings(rendering_backend='Uninstalled')
    assert settings.rendering_backend == 'uninstalled'


@pytest.fixture
def installed_backends(tmp_path, monkeypatch):
    """Put two real distributions, each providing a backend, on sys.path."""
    names = ('fake_backend_one', 'fake_backend_two')
    for name in names:
        (tmp_path / f'{name}.py').write_text('class Canvas: pass\n')
        dist_info = tmp_path / f'{name}-1.0.dist-info'
        dist_info.mkdir()
        (dist_info / 'METADATA').write_text(
            f'Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n'
        )
        (dist_info / 'entry_points.txt').write_text(
            f'[{ENTRY_POINT_GROUP}]\n{name} = {name}:Canvas\n'
        )
    monkeypatch.syspath_prepend(tmp_path)
    yield names
    for name in names:
        sys.modules.pop(name, None)


def test_only_the_selected_backend_is_imported(installed_backends):
    one, two = installed_backends

    # Neither listing the backends nor building the settings runs their code.
    assert {one, two} <= set(available_backends())
    ExperimentalSettings.model_json_schema()
    ExperimentalSettings(rendering_backend=one)
    assert one not in sys.modules
    assert two not in sys.modules

    assert load_canvas_class(one) is sys.modules[one].Canvas
    assert two not in sys.modules
