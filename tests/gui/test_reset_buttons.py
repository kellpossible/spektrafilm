from __future__ import annotations

import os
from dataclasses import fields
from types import SimpleNamespace

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy import QtWidgets

from spektrafilm_gui import app as app_module
from spektrafilm_gui import controller as controller_module
from spektrafilm_gui.controller import GuiController
from spektrafilm_gui.state import PROJECT_DEFAULT_GUI_STATE, clone_gui_state
from spektrafilm_gui.state_bridge import (
    GUI_STATE_SECTION_NAMES,
    apply_default_gui_state,
    apply_gui_state,
    collect_gui_state,
)
from spektrafilm_gui.widget_editors import (
    BoolEditor,
    EnumEditor,
    FloatEditor,
    FloatTupleEditor,
    IntEditor,
    IntTupleEditor,
    ResettableField,
)
from spektrafilm_gui.widgets import create_widget_bundle

from .helpers import FakeViewer

pytestmark = pytest.mark.integration


@pytest.fixture(scope='module')
def qt_app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _shows_reset(field: ResettableField) -> bool:
    # ``isHidden`` reports the button's own state, whether or not its window is shown.
    return not field.reset_button.isHidden()


# These two are set with the toggles of the footer; their own editors are never shown.
_FOOTER_SETTINGS = {'simulation.auto_preview', 'simulation.scan_film'}


def _modified_fields(widgets) -> set[str]:
    modified = {
        f'{section_name}.{field_info.name}'
        for section_name in GUI_STATE_SECTION_NAMES
        for field_info in fields(type(getattr(PROJECT_DEFAULT_GUI_STATE, section_name)))
        if getattr(widgets, section_name).field(field_info.name).is_modified()
    }
    return modified - _FOOTER_SETTINGS


@pytest.mark.parametrize(
    ('make_editor', 'default', 'changed'),
    [
        (BoolEditor, False, True),
        (BoolEditor, True, False),
        (IntEditor, 98, 80),
        (FloatEditor, 1.0, 1.5),
        (lambda: EnumEditor(['sRGB', 'Display P3', 'ProPhoto RGB']), 'Display P3', 'sRGB'),
        (lambda: FloatTupleEditor(3), (1.0, 2.0, 4.0), (1.0, 2.5, 4.0)),
        (lambda: IntTupleEditor(3), (0, 1, 2), (2, 1, 0)),
    ],
    ids=['bool-off', 'bool-on', 'int', 'float', 'enum', 'float-tuple', 'int-tuple'],
)
def test_reset_button_shows_only_while_the_value_differs_from_the_default(qt_app, make_editor, default, changed) -> None:
    editor = make_editor()
    editor.value = default
    field = ResettableField(editor)
    # Nothing to go back to yet.
    assert not _shows_reset(field)

    field.set_default(default)
    assert not field.is_modified()
    assert not _shows_reset(field)

    editor.value = changed
    assert field.is_modified()
    assert _shows_reset(field)

    editor.value = default
    assert not _shows_reset(field)

    editor.value = changed
    field.reset_button.click()
    assert editor.value == default
    assert not _shows_reset(field)


def test_reset_button_has_no_default_until_one_is_set(qt_app) -> None:
    editor = IntEditor()
    editor.value = 7
    field = ResettableField(editor)

    editor.value = 9
    field.reset()

    assert editor.value == 9
    assert not _shows_reset(field)


def test_a_default_the_editor_rounds_is_not_a_change(qt_app) -> None:
    editor = FloatEditor(decimals=2)
    field = ResettableField(editor)
    field.set_default(0.125)

    # The editor shows two decimals, so it cannot hold the default exactly.
    editor.value = 0.125
    assert editor.value != 0.125
    assert not _shows_reset(field)

    editor.value = round(editor.value + 0.01, 2)
    assert _shows_reset(field)

    field.reset()
    assert not _shows_reset(field)


def test_one_changed_element_of_a_tuple_shows_the_reset_and_it_restores_all(qt_app) -> None:
    editor = FloatTupleEditor(3)
    field = ResettableField(editor)
    field.set_default((0.8, 1.0, 2.0))
    field.reset()
    assert not _shows_reset(field)

    editor.editors[2].setValue(3.0)
    assert _shows_reset(field)
    editor.editors[0].setValue(0.1)

    field.reset_button.click()

    assert editor.value == (0.8, 1.0, 2.0)
    assert not _shows_reset(field)


def test_changing_the_default_updates_the_button(qt_app) -> None:
    editor = IntEditor()
    editor.value = 5
    field = ResettableField(editor)
    field.set_default(5)
    assert not _shows_reset(field)

    field.set_default(8)
    assert _shows_reset(field)
    assert field.default == 8

    field.reset()
    assert editor.value == 8


def test_reset_announces_the_change_like_an_edit(qt_app) -> None:
    editor = FloatEditor()
    field = ResettableField(editor)
    field.set_default(1.0)
    editor.value = 2.0
    changes: list[float] = []
    editor.valueChanged.connect(changes.append)

    field.reset_button.click()

    assert changes == [1.0]


def test_resetting_a_choice_announces_it_as_a_choice_made_by_the_user(qt_app) -> None:
    editor = EnumEditor(['kodak_gold_200', 'kodak_portra_400'])
    field = ResettableField(editor)
    field.set_default('kodak_gold_200')
    editor.value = 'kodak_portra_400'
    activated: list[str] = []
    editor.textActivated.connect(activated.append)

    field.reset_button.click()

    assert activated == ['kodak_gold_200']


@pytest.mark.parametrize(
    ('default', 'expected'),
    [(True, 'on'), (False, 'off'), (98, '98'), (0.25, '0.25'), ('sRGB', 'sRGB'), ((1.0, 2.5, 4.0), '1, 2.5, 4')],
)
def test_reset_button_tooltip_names_the_default(qt_app, default, expected) -> None:
    field = ResettableField(IntEditor())

    field.set_default(default)

    assert field.reset_button.toolTip() == f'Reset to default: {expected}'


def test_hidden_reset_button_keeps_its_place_so_the_editor_does_not_move(qt_app) -> None:
    editor = FloatEditor()
    field = ResettableField(editor)
    field.set_default(1.0)
    field.resize(200, 24)
    field.show()
    qt_app.processEvents()
    assert field.reset_button.sizePolicy().retainSizeWhenHidden()
    geometry_at_default = editor.geometry()

    editor.value = 2.0
    qt_app.processEvents()

    assert _shows_reset(field)
    assert editor.geometry() == geometry_at_default
    assert field.reset_button.geometry().left() >= editor.geometry().right()


def test_every_setting_has_a_reset_button(qt_app) -> None:
    widgets = create_widget_bundle()

    for section_name in GUI_STATE_SECTION_NAMES:
        section = getattr(widgets, section_name)
        for field_info in fields(type(getattr(PROJECT_DEFAULT_GUI_STATE, section_name))):
            editor = getattr(section, field_info.name)
            field = section.field(field_info.name)
            assert field.editor is editor
            assert editor.parentWidget() is field, f'{section_name}.{field_info.name}'


def test_settings_shown_in_other_sections_keep_their_reset_button(qt_app) -> None:
    widgets = create_widget_bundle()

    placements = [
        (widgets.output, widgets.simulation, 'saving_quality'),
        (widgets.output, widgets.simulation, 'output_color_space'),
        (widgets.exposure_control, widgets.simulation, 'exposure_compensation_ev'),
        (widgets.scanner, widgets.simulation, 'scan_white_correction'),
        (widgets.scanner, widgets.simulation, 'scan_white_level'),
        (widgets.preview_crop, widgets.input_image, 'crop_size'),
        (widgets.tune, widgets.special, 'film_gamma_factor'),
        (widgets.special, widgets.simulation, 'print_illuminant'),
        (widgets.display, widgets.display, 'preview_max_size'),
    ]
    for shown_in, owner, field_name in placements:
        assert shown_in.isAncestorOf(owner.field(field_name).reset_button), field_name


def test_no_setting_is_marked_as_changed_at_the_default_state(qt_app) -> None:
    widgets = create_widget_bundle()
    apply_gui_state(PROJECT_DEFAULT_GUI_STATE, widgets=widgets)

    apply_default_gui_state(PROJECT_DEFAULT_GUI_STATE, widgets=widgets)

    assert _modified_fields(widgets) == set()


def test_only_the_changed_settings_are_marked(qt_app) -> None:
    widgets = create_widget_bundle()
    apply_gui_state(PROJECT_DEFAULT_GUI_STATE, widgets=widgets)
    apply_default_gui_state(PROJECT_DEFAULT_GUI_STATE, widgets=widgets)

    widgets.simulation.exposure_compensation_ev.value = 1.5
    widgets.grain.active.value = not widgets.grain.active.value
    widgets.halation.halation_strength.value = (10.0, 5.0, 2.0)
    widgets.simulation.saving_bit_depth.value = '16 bit'

    assert _modified_fields(widgets) == {
        'simulation.exposure_compensation_ev',
        'grain.active',
        'halation.halation_strength',
        'simulation.saving_bit_depth',
    }

    widgets.grain.field('active').reset_button.click()
    widgets.halation.field('halation_strength').reset_button.click()

    assert _modified_fields(widgets) == {'simulation.exposure_compensation_ev', 'simulation.saving_bit_depth'}
    assert collect_gui_state(widgets=widgets).halation == PROJECT_DEFAULT_GUI_STATE.halation


def test_fields_sharing_a_row_stay_compact(qt_app) -> None:
    widgets = create_widget_bundle()
    maximum = QtWidgets.QSizePolicy.Maximum

    assert widgets.simulation.field('scan_white_correction').sizePolicy().horizontalPolicy() == maximum
    assert widgets.simulation.field('scan_white_level').sizePolicy().horizontalPolicy() != maximum
    assert widgets.simulation.field('auto_exposure').sizePolicy().horizontalPolicy() != maximum


def test_apply_default_gui_state_skips_sections_without_reset_buttons() -> None:
    captured: list[object] = []
    widgets = SimpleNamespace(
        grain=SimpleNamespace(set_default_state=captured.append),
        halation=SimpleNamespace(),
    )

    apply_default_gui_state(PROJECT_DEFAULT_GUI_STATE, widgets=widgets)

    assert captured == [PROJECT_DEFAULT_GUI_STATE.grain]


def _make_app(monkeypatch, qt_app, default_state=PROJECT_DEFAULT_GUI_STATE):
    """The real controls and controller, wired as in the application."""
    monkeypatch.setattr(controller_module, 'set_status', lambda *args, **kwargs: None)
    monkeypatch.setattr(controller_module, 'set_canvas_background', lambda viewer, *, gray_18_canvas: None)
    monkeypatch.setattr(controller_module, 'dialog_parent', lambda viewer: None)
    widgets = create_widget_bundle()
    apply_gui_state(default_state, widgets=widgets)
    controller = GuiController(viewer=FakeViewer(), widgets=widgets)
    app_module.connect_controller_signals(controller, widgets)
    controller.set_default_gui_state(collect_gui_state(widgets=widgets))
    return widgets, controller


def _choose(editor: EnumEditor, value: str) -> None:
    """Pick a value in a combo box as the user does."""
    editor.value = value
    editor.textActivated.emit(value)


def test_the_start_up_state_is_the_default(monkeypatch, qt_app) -> None:
    start_up_state = clone_gui_state(PROJECT_DEFAULT_GUI_STATE)
    start_up_state.simulation.exposure_compensation_ev = 0.5
    widgets, _controller = _make_app(monkeypatch, qt_app, start_up_state)

    assert _modified_fields(widgets) == set()

    widgets.simulation.exposure_compensation_ev.value = 0.0
    assert _modified_fields(widgets) == {'simulation.exposure_compensation_ev'}

    widgets.simulation.field('exposure_compensation_ev').reset_button.click()
    assert widgets.simulation.exposure_compensation_ev.value == 0.5


def test_settings_set_by_the_film_profile_take_their_default_from_the_selected_film(monkeypatch, qt_app) -> None:
    widgets, _controller = _make_app(monkeypatch, qt_app)
    negative_ratio = widgets.couplers.dir_couplers_ratio.value

    # A slide film has its own coupler ratios.
    _choose(widgets.simulation.film_stock, 'fujifilm_velvia_100')

    slide_ratio = widgets.couplers.dir_couplers_ratio.value
    assert slide_ratio != negative_ratio
    # Only the film itself differs from the defaults: its own settings are at their default.
    assert _modified_fields(widgets) == {'simulation.film_stock'}
    # The editors show two decimals of the profile's ratios.
    assert widgets.couplers.field('dir_couplers_ratio').default == pytest.approx(slide_ratio, abs=0.005)

    widgets.couplers.dir_couplers_ratio.value = (0.5, 0.5, 0.5)
    assert _modified_fields(widgets) == {'simulation.film_stock', 'couplers.dir_couplers_ratio'}
    widgets.couplers.field('dir_couplers_ratio').reset_button.click()
    assert widgets.couplers.dir_couplers_ratio.value == pytest.approx(slide_ratio)


def test_resetting_the_film_profile_applies_the_default_film(monkeypatch, qt_app) -> None:
    widgets, _controller = _make_app(monkeypatch, qt_app)
    default_film = widgets.simulation.film_stock.value
    negative_ratio = widgets.couplers.dir_couplers_ratio.value
    _choose(widgets.simulation.film_stock, 'fujifilm_velvia_100')

    widgets.simulation.field('film_stock').reset_button.click()

    assert widgets.simulation.film_stock.value == default_film
    assert widgets.couplers.dir_couplers_ratio.value == pytest.approx(negative_ratio)
    assert _modified_fields(widgets) == set()


def test_saving_the_current_state_as_default_makes_it_the_default(monkeypatch, qt_app) -> None:
    widgets, controller = _make_app(monkeypatch, qt_app)
    saved: list[object] = []
    monkeypatch.setattr(controller_module, 'save_default_gui_state', saved.append)
    widgets.simulation.exposure_compensation_ev.value = 1.5
    assert _modified_fields(widgets) == {'simulation.exposure_compensation_ev'}

    controller.save_current_as_default()

    assert len(saved) == 1
    assert _modified_fields(widgets) == set()
    widgets.simulation.exposure_compensation_ev.value = 0.0
    widgets.simulation.field('exposure_compensation_ev').reset_button.click()
    assert widgets.simulation.exposure_compensation_ev.value == 1.5


def test_a_default_that_could_not_be_saved_does_not_become_the_default(monkeypatch, qt_app) -> None:
    widgets, controller = _make_app(monkeypatch, qt_app)

    def fail(state) -> None:
        raise OSError('disk full')

    monkeypatch.setattr(controller_module, 'save_default_gui_state', fail)
    monkeypatch.setattr(controller_module.QMessageBox, 'critical', staticmethod(lambda *args: None))
    widgets.simulation.exposure_compensation_ev.value = 1.5

    controller.save_current_as_default()

    assert _modified_fields(widgets) == {'simulation.exposure_compensation_ev'}


def test_restoring_the_factory_default_makes_it_the_default(monkeypatch, qt_app) -> None:
    start_up_state = clone_gui_state(PROJECT_DEFAULT_GUI_STATE)
    start_up_state.simulation.exposure_compensation_ev = 0.5
    widgets, controller = _make_app(monkeypatch, qt_app, start_up_state)
    monkeypatch.setattr(controller_module, 'clear_saved_default_gui_state', lambda: None)

    controller.restore_factory_default()

    assert widgets.simulation.exposure_compensation_ev.value == PROJECT_DEFAULT_GUI_STATE.simulation.exposure_compensation_ev
    assert _modified_fields(widgets) == set()
    assert widgets.simulation.field('exposure_compensation_ev').default == PROJECT_DEFAULT_GUI_STATE.simulation.exposure_compensation_ev


def test_a_state_loaded_from_a_file_is_marked_against_the_default(monkeypatch, qt_app) -> None:
    widgets, controller = _make_app(monkeypatch, qt_app)
    loaded_state = clone_gui_state(PROJECT_DEFAULT_GUI_STATE)
    loaded_state.simulation.exposure_compensation_ev = 2.0
    loaded_state.simulation.film_stock = 'fujifilm_velvia_100'
    loaded_state.couplers.dir_couplers_ratio = (0.342, 0.234, 0.153)
    monkeypatch.setattr(
        controller_module.QFileDialog,
        'getOpenFileName',
        staticmethod(lambda *args, **kwargs: ('state.json', 'JSON (*.json)')),
    )
    monkeypatch.setattr(controller_module, 'load_dialog_dir', lambda key: '')
    monkeypatch.setattr(controller_module, 'save_dialog_dir', lambda key, directory: None)
    monkeypatch.setattr(controller_module, 'load_gui_state_from_path', lambda path: loaded_state)

    controller.load_state_from_file()

    # The coupler ratios in the file are those of its film, so they are not a change.
    assert _modified_fields(widgets) == {'simulation.exposure_compensation_ev', 'simulation.film_stock'}

    widgets.simulation.field('exposure_compensation_ev').reset_button.click()
    assert widgets.simulation.exposure_compensation_ev.value == PROJECT_DEFAULT_GUI_STATE.simulation.exposure_compensation_ev


def test_create_app_makes_the_start_up_controls_the_default(monkeypatch) -> None:
    captured: dict[str, object] = {}
    fake_widgets = SimpleNamespace(display=SimpleNamespace(gray_18_canvas=SimpleNamespace(isChecked=lambda: True)))
    collected_state = object()
    fake_controller = SimpleNamespace(
        load_dropped_file=object(),
        set_default_gui_state=lambda state: captured.setdefault('default_state', state),
    )
    monkeypatch.setattr(app_module, '_apply_app_palette', lambda: None)
    monkeypatch.setattr(app_module, '_create_viewer', lambda: object())
    monkeypatch.setattr(app_module, '_create_widgets', lambda: fake_widgets)
    monkeypatch.setattr(app_module, 'load_default_gui_state', lambda: object())
    monkeypatch.setattr(app_module, 'apply_gui_state', lambda state, *, widgets: None)
    monkeypatch.setattr(app_module, 'collect_gui_state', lambda *, widgets: collected_state)
    monkeypatch.setattr(app_module, 'initialize_controller', lambda *, viewer, widgets: fake_controller)
    monkeypatch.setattr(
        app_module,
        'build_main_window_for_app',
        lambda *, viewer, widgets: SimpleNamespace(file_dropped=SimpleNamespace(connect=lambda slot: None)),
    )
    monkeypatch.setattr(app_module, '_warmup_launch_input_path', lambda state: None)
    monkeypatch.setattr(app_module, '_schedule_background_warmup', lambda: None)

    app_module.create_app()

    assert captured['default_state'] is collected_state
