from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from spektrafilm_gui import controller as controller_module
from spektrafilm_gui.controller import (
    GuiController,
    OUTPUT_CCTF_ENCODING_KEY,
    OUTPUT_COLOR_SPACE_KEY,
    OUTPUT_DISPLAY_TRANSFORM_KEY,
    OUTPUT_FLOAT_DATA_KEY,
)

from .helpers import FakeLayer, StubToggle, make_test_controller_gui_state


pytestmark = pytest.mark.integration


def _make_output_layer(
    float_image: np.ndarray,
    *,
    output_color_space: str,
    output_cctf_encoding: bool,
    output_display_transform: bool = False,
) -> FakeLayer:
    return FakeLayer(
        np.uint8(float_image * 255),
        metadata={
            OUTPUT_FLOAT_DATA_KEY: float_image,
            OUTPUT_COLOR_SPACE_KEY: output_color_space,
            OUTPUT_CCTF_ENCODING_KEY: output_cctf_encoding,
            OUTPUT_DISPLAY_TRANSFORM_KEY: output_display_transform,
        },
    )


def _configure_save_output(
    monkeypatch,
    controller: GuiController,
    output_layer: FakeLayer,
    gui_state,
    captured: dict[str, object],
    *,
    dialog_result: tuple[str, str] = ('output.png', 'PNG (*.png)'),
    remembered_extension: str = '',
    output_is_current_scan: bool = True,
) -> None:
    def fake_get_save_file_name(parent, title, initial, file_filter, selected_filter):
        captured['dialog'] = {'initial': initial, 'filters': file_filter, 'selected_filter': selected_filter}
        return dialog_result

    # The output layer holds a scan of the loaded input made with these settings,
    # or a preview of it.
    controller._current_input_image = np.zeros((4, 4, 3), dtype=np.float32)
    controller._output_scan_settings = controller_module._scan_settings(gui_state) if output_is_current_scan else None
    monkeypatch.setattr(controller, '_output_layer', lambda: output_layer)
    monkeypatch.setattr(controller_module, 'dialog_parent', lambda viewer: None)
    monkeypatch.setattr(controller_module, 'set_status', lambda viewer, message: captured.setdefault('status', message))
    monkeypatch.setattr(controller_module, 'load_dialog_dir', lambda key: '')
    monkeypatch.setattr(controller_module, 'save_dialog_dir', lambda key, directory: None)
    monkeypatch.setattr(controller_module, 'load_dialog_extension', lambda key: remembered_extension)
    monkeypatch.setattr(
        controller_module,
        'save_dialog_extension',
        lambda key, extension: captured.update({'remembered_extension': extension}),
    )
    monkeypatch.setattr(controller_module.QFileDialog, 'getSaveFileName', staticmethod(fake_get_save_file_name))
    monkeypatch.setattr(controller_module, 'collect_gui_state', lambda *, widgets: gui_state)


def _capture_saved_output(monkeypatch, captured: dict[str, object], *, metadata_warnings: tuple[str, ...] = ()) -> None:
    def fake_save_image(filepath, image_data) -> None:
        captured.setdefault('saved', (filepath, image_data.copy()))

    def fake_save_image_with_metadata(filepath, image_data, *, save_image, **metadata) -> list[str]:
        captured.setdefault('metadata', metadata)
        save_image(filepath, image_data)
        return list(metadata_warnings)

    monkeypatch.setattr(controller_module, 'save_image', fake_save_image)
    monkeypatch.setattr(controller_module, 'save_image_with_metadata', fake_save_image_with_metadata)


def _run_save_output_case(
    monkeypatch,
    *,
    float_value: float,
    output_color_space: str,
    output_cctf_encoding: bool,
    saving_color_space: str,
    saving_cctf_encoding: bool,
    converted_delta: float | None,
) -> dict[str, object]:
    float_image = np.full((2, 2, 3), float_value, dtype=np.float32)
    output_layer = _make_output_layer(
        float_image,
        output_color_space=output_color_space,
        output_cctf_encoding=output_cctf_encoding,
    )
    controller = GuiController(viewer=object(), widgets=object())
    captured: dict[str, object] = {}
    gui_state = make_test_controller_gui_state()
    gui_state.simulation.saving_color_space = saving_color_space
    gui_state.simulation.saving_cctf_encoding = saving_cctf_encoding

    _configure_save_output(monkeypatch, controller, output_layer, gui_state, captured)

    if converted_delta is None:
        def fail_rgb_to_rgb(*args, **kwargs):
            raise AssertionError('RGB_to_RGB should not be called when color spaces and encoding flags match')

        monkeypatch.setattr(
            controller_module.colour,
            'RGB_to_RGB',
            fail_rgb_to_rgb,
        )
    else:
        def fake_rgb_to_rgb(image_data, input_color_space, output_color_space, apply_cctf_decoding, apply_cctf_encoding):
            captured['rgb_to_rgb'] = {
                'image_data': image_data.copy(),
                'input_color_space': input_color_space,
                'output_color_space': output_color_space,
                'apply_cctf_decoding': apply_cctf_decoding,
                'apply_cctf_encoding': apply_cctf_encoding,
            }
            return image_data + converted_delta

        monkeypatch.setattr(controller_module.colour, 'RGB_to_RGB', fake_rgb_to_rgb)

    _capture_saved_output(monkeypatch, captured)
    controller.save_output_layer()
    captured['float_image'] = float_image
    return captured


def _capture_status(monkeypatch) -> dict[str, object]:
    captured: dict[str, object] = {}

    def fake_set_status(_viewer, message) -> None:
        captured.setdefault('status', message)

    monkeypatch.setattr(controller_module, 'set_status', fake_set_status)
    return captured


def _assert_fallback_preview(preview: np.ndarray, status: str, *, expected_status: str) -> None:
    assert preview.dtype == np.uint8
    assert status == expected_status


def _assert_preview_conversion(
    preview: np.ndarray,
    status: str,
    *,
    expected_shape: tuple[int, int, int],
    expected_status: str,
    expected_center: np.ndarray,
    expected_corner: np.ndarray | None = None,
) -> None:
    assert preview.shape == expected_shape
    assert status == expected_status
    center_row = expected_shape[0] // 2
    center_col = expected_shape[1] // 2
    np.testing.assert_array_equal(preview[center_row, center_col], expected_center)
    if expected_corner is not None:
        np.testing.assert_array_equal(preview[0, 0], expected_corner)


def _make_display_transform_controller(*, with_toggle: bool) -> tuple[GuiController, StubToggle | None]:
    if not with_toggle:
        return GuiController(viewer=object(), widgets=object()), None

    toggle = StubToggle(True)
    controller = GuiController(
        viewer=object(),
        widgets=SimpleNamespace(display=SimpleNamespace(use_display_transform=toggle)),
    )
    return controller, toggle


def test_set_output_interpolation_mode_updates_visible_output_layer(monkeypatch) -> None:
    output_layer = FakeLayer(np.zeros((2, 2, 3), dtype=np.uint8), name='output')
    controller = GuiController(viewer=object(), widgets=object())
    monkeypatch.setattr(controller, '_output_layer', lambda: output_layer)

    controller.set_output_interpolation_mode('nearest')

    assert getattr(output_layer, 'interpolation2d') == 'nearest'


@pytest.mark.parametrize(
    (
        'float_value',
        'output_color_space',
        'output_cctf_encoding',
        'saving_color_space',
        'saving_cctf_encoding',
        'converted_delta',
        'expected_input_space',
        'expected_output_space',
        'expected_saved_delta',
    ),
    [
        (0.25, 'sRGB', True, 'Display P3', False, 0.1, 'sRGB', 'Display P3', 0.1),
        (0.5, 'Display P3', True, 'Display P3', True, None, None, None, 0.0),
        (0.5, 'Display P3', True, 'Display P3', False, -0.1, 'Display P3', 'Display P3', -0.1),
    ],
    ids=['convert-color-space', 'skip-matching-render-metadata', 'reencode-cctf-only'],
)
def test_save_output_layer_respects_recorded_render_metadata(
    monkeypatch,
    float_value: float,
    output_color_space: str,
    output_cctf_encoding: bool,
    saving_color_space: str,
    saving_cctf_encoding: bool,
    converted_delta: float | None,
    expected_input_space: str | None,
    expected_output_space: str | None,
    expected_saved_delta: float,
) -> None:
    captured = _run_save_output_case(
        monkeypatch,
        float_value=float_value,
        output_color_space=output_color_space,
        output_cctf_encoding=output_cctf_encoding,
        saving_color_space=saving_color_space,
        saving_cctf_encoding=saving_cctf_encoding,
        converted_delta=converted_delta,
    )

    if converted_delta is None:
        assert 'rgb_to_rgb' not in captured
    else:
        rgb_to_rgb_call = captured['rgb_to_rgb']
        np.testing.assert_allclose(rgb_to_rgb_call['image_data'], captured['float_image'])
        assert rgb_to_rgb_call['input_color_space'] == expected_input_space
        assert rgb_to_rgb_call['output_color_space'] == expected_output_space
        assert rgb_to_rgb_call['apply_cctf_decoding'] is True
        assert rgb_to_rgb_call['apply_cctf_encoding'] is False

    saved_path, saved_image = captured['saved']
    assert saved_path == 'output.png'
    np.testing.assert_allclose(saved_image, captured['float_image'] + expected_saved_delta)


def _save_output_with_metadata(monkeypatch, *, metadata_warnings: tuple[str, ...]) -> dict[str, object]:
    float_image = np.full((2, 2, 3), 0.5, dtype=np.float32)
    output_layer = _make_output_layer(float_image, output_color_space='Display P3', output_cctf_encoding=True)
    controller = GuiController(viewer=object(), widgets=object())
    controller._output_provenance = controller_module.OutputProvenance(
        source_path='photo.dng',
        source_is_raw=True,
        film_stock='kodak_gold_200',
        print_paper='kodak_supra_endura',
    )
    captured: dict[str, object] = {}
    gui_state = make_test_controller_gui_state()
    gui_state.simulation.saving_color_space = 'Display P3'
    gui_state.simulation.saving_cctf_encoding = True
    _configure_save_output(monkeypatch, controller, output_layer, gui_state, captured)
    _capture_saved_output(monkeypatch, captured, metadata_warnings=metadata_warnings)

    controller.save_output_layer()
    return captured


def test_save_output_layer_records_output_provenance_and_saving_colour_space(monkeypatch) -> None:
    captured = _save_output_with_metadata(monkeypatch, metadata_warnings=())

    assert captured['metadata'] == {
        'provenance': controller_module.OutputProvenance(
            source_path='photo.dng',
            source_is_raw=True,
            film_stock='kodak_gold_200',
            print_paper='kodak_supra_endura',
        ),
        'color_space': 'Display P3',
        'cctf_encoded': True,
        'bit_depth': 8,
        'quality': 98,
    }
    assert captured['saved'][0] == 'output.png'
    assert captured['status'] == 'Saved output image to output.png as 8 bit PNG'


def test_save_output_layer_reports_metadata_warnings_in_the_status(monkeypatch) -> None:
    captured = _save_output_with_metadata(monkeypatch, metadata_warnings=('metadata of photo.dng could not be read: bad file',))

    assert captured['status'] == 'Saved output image to output.png as 8 bit PNG (metadata of photo.dng could not be read: bad file)'


_OUTPUT_FILTERS = 'JPEG (*.jpeg *.jpg);;PNG (*.png);;TIFF (*.tif *.tiff);;OpenEXR (*.exr);;JPEG XL (*.jxl)'


def _save_output_through_dialog(
    monkeypatch,
    *,
    dialog_result: tuple[str, str],
    remembered_extension: str = '',
    input_path: str | None = None,
    saving_bit_depth: str = '8 bit',
    saving_quality: int = 98,
) -> dict[str, object]:
    float_image = np.full((2, 2, 3), 0.5, dtype=np.float32)
    output_layer = _make_output_layer(float_image, output_color_space='Display P3', output_cctf_encoding=True)
    controller = GuiController(viewer=object(), widgets=object())
    controller._current_input_path = input_path
    captured: dict[str, object] = {}
    gui_state = make_test_controller_gui_state()
    gui_state.simulation.saving_color_space = 'Display P3'
    gui_state.simulation.saving_cctf_encoding = True
    gui_state.simulation.saving_bit_depth = saving_bit_depth
    gui_state.simulation.saving_quality = saving_quality
    _configure_save_output(
        monkeypatch,
        controller,
        output_layer,
        gui_state,
        captured,
        dialog_result=dialog_result,
        remembered_extension=remembered_extension,
    )
    _capture_saved_output(monkeypatch, captured)

    controller.save_output_layer()
    return captured


def test_save_dialog_offers_one_filter_per_format(monkeypatch) -> None:
    captured = _save_output_through_dialog(monkeypatch, dialog_result=('output.png', 'PNG (*.png)'))

    assert captured['dialog']['filters'] == _OUTPUT_FILTERS


@pytest.mark.parametrize(
    ('remembered_extension', 'input_path', 'expected_name', 'expected_filter'),
    [
        ('', None, 'output.png', 'PNG (*.png)'),
        ('', '/photos/IMG_0001.dng', 'IMG_0001.jpeg', 'JPEG (*.jpeg *.jpg)'),
        ('jxl', '/photos/IMG_0001.dng', 'IMG_0001.jxl', 'JPEG XL (*.jxl)'),
        ('tiff', None, 'output.tiff', 'TIFF (*.tif *.tiff)'),
        ('bmp', None, 'output.png', 'PNG (*.png)'),
    ],
    ids=['first-save-without-input', 'first-save-with-input', 'remembered-format', 'remembered-alternate-extension', 'forgotten-format'],
)
def test_save_dialog_starts_on_the_last_used_format(
    monkeypatch,
    remembered_extension: str,
    input_path: str | None,
    expected_name: str,
    expected_filter: str,
) -> None:
    captured = _save_output_through_dialog(
        monkeypatch,
        dialog_result=('', ''),
        remembered_extension=remembered_extension,
        input_path=input_path,
    )

    assert captured['dialog']['initial'] == expected_name
    assert captured['dialog']['selected_filter'] == expected_filter
    assert 'saved' not in captured
    assert 'remembered_extension' not in captured


@pytest.mark.parametrize(
    ('dialog_result', 'expected_path', 'expected_remembered'),
    [
        (('/out/scan.JXL', 'JPEG XL (*.jxl)'), '/out/scan.JXL', 'jxl'),
        (('/out/scan.tif', 'PNG (*.png)'), '/out/scan.tif', 'tif'),
        # Some platforms do not add the extension of the chosen format.
        (('/out/scan', 'TIFF (*.tif *.tiff)'), '/out/scan.tif', 'tif'),
        (('/out/scan', ''), '/out/scan.png', 'png'),
        # Some platforms keep the offered extension when another format is chosen.
        (('/out/scan.png', 'JPEG XL (*.jxl)'), '/out/scan.jxl', 'jxl'),
        (('/out/scan.jpg', 'TIFF (*.tif *.tiff)'), '/out/scan.tif', 'tif'),
        (('/out/scan.tiff', 'TIFF (*.tif *.tiff)'), '/out/scan.tiff', 'tiff'),
        (('/out/my.photo.png', 'OpenEXR (*.exr)'), '/out/my.photo.exr', 'exr'),
    ],
    ids=[
        'typed-extension',
        'typed-extension-wins-over-offered-filter',
        'extension-from-filter',
        'extension-from-default',
        'chosen-format-replaces-offered-extension',
        'chosen-format-replaces-other-extension',
        'chosen-format-keeps-its-alternate-extension',
        'chosen-format-keeps-dots-in-the-name',
    ],
)
def test_save_output_layer_takes_the_format_from_the_extension_or_the_chosen_filter(
    monkeypatch,
    dialog_result: tuple[str, str],
    expected_path: str,
    expected_remembered: str,
) -> None:
    captured = _save_output_through_dialog(monkeypatch, dialog_result=dialog_result)

    assert captured['saved'][0] == expected_path
    assert captured['remembered_extension'] == expected_remembered


@pytest.mark.parametrize(
    ('existing', 'returned_name', 'selected_filter', 'expected_name'),
    [
        ('scan.png', 'scan', 'PNG (*.png)', 'scan_01.png'),
        ('scan.jxl', 'scan.png', 'JPEG XL (*.jxl)', 'scan_01.jxl'),
    ],
    ids=['extension-added', 'extension-replaced'],
)
def test_save_output_layer_does_not_replace_a_file_the_dialog_never_asked_about(
    monkeypatch,
    tmp_path,
    existing: str,
    returned_name: str,
    selected_filter: str,
    expected_name: str,
) -> None:
    (tmp_path / existing).write_bytes(b'existing')

    captured = _save_output_through_dialog(monkeypatch, dialog_result=(str(tmp_path / returned_name), selected_filter))

    assert captured['saved'][0] == str(tmp_path / expected_name)


def test_save_output_layer_rejects_and_does_not_remember_an_unsupported_extension(monkeypatch) -> None:
    errors: list[str] = []
    monkeypatch.setattr(
        controller_module.QMessageBox,
        'critical',
        staticmethod(lambda parent, title, message: errors.append(message)),
    )

    captured = _save_output_through_dialog(monkeypatch, dialog_result=('/out/scan.bmp', 'PNG (*.png)'))

    assert errors == ['Failed to save output image.\n\nUnsupported file extension: bmp']
    assert 'saved' not in captured
    assert 'status' not in captured
    assert 'remembered_extension' not in captured


@pytest.mark.parametrize(
    ('filename', 'saving_bit_depth', 'saving_quality', 'expected_bit_depth', 'expected_description'),
    [
        ('scan.jpeg', '8 bit', 85, 8, '8 bit JPEG, quality 85'),
        ('scan.jpeg', '32 bit float', 85, 32, '8 bit JPEG, quality 85'),
        ('scan.png', '16 bit', 85, 16, '16 bit PNG'),
        ('scan.tif', '32 bit float', 85, 32, '32 bit float TIFF'),
        ('scan.exr', '8 bit', 85, 8, '16 bit float OpenEXR'),
        ('scan.jxl', '16 bit', 100, 16, '16 bit JPEG XL, lossless'),
    ],
)
def test_save_output_layer_applies_the_saving_bit_depth_and_quality(
    monkeypatch,
    filename: str,
    saving_bit_depth: str,
    saving_quality: int,
    expected_bit_depth: int,
    expected_description: str,
) -> None:
    captured = _save_output_through_dialog(
        monkeypatch,
        dialog_result=(filename, ''),
        saving_bit_depth=saving_bit_depth,
        saving_quality=saving_quality,
    )

    assert captured['metadata']['bit_depth'] == expected_bit_depth
    assert captured['metadata']['quality'] == saving_quality
    assert captured['status'] == f'Saved output image to {filename} as {expected_description}'


@pytest.mark.parametrize(
    ('filename', 'saving_bit_depth', 'expected_type'),
    [('scan.png', '16 bit', 'uint16'), ('scan.tif', '32 bit float', 'float'), ('scan.jpeg', '16 bit', 'uint8')],
)
def test_save_output_layer_writes_a_file_with_the_saving_bit_depth(
    monkeypatch,
    tmp_path,
    filename: str,
    saving_bit_depth: str,
    expected_type: str,
) -> None:
    float_image = np.full((2, 2, 3), 0.5, dtype=np.float32)
    output_layer = _make_output_layer(float_image, output_color_space='sRGB', output_cctf_encoding=True)
    controller = GuiController(viewer=object(), widgets=object())
    captured: dict[str, object] = {}
    gui_state = make_test_controller_gui_state()
    gui_state.simulation.saving_color_space = 'sRGB'
    gui_state.simulation.saving_cctf_encoding = True
    gui_state.simulation.saving_bit_depth = saving_bit_depth
    output = tmp_path / filename
    _configure_save_output(monkeypatch, controller, output_layer, gui_state, captured, dialog_result=(str(output), ''))

    controller.save_output_layer()

    import OpenImageIO as oiio

    image_input = oiio.ImageInput.open(str(output))
    try:
        assert str(image_input.spec().format) == expected_type
    finally:
        image_input.close()


def test_save_output_layer_writes_jpeg_xl(monkeypatch, tmp_path) -> None:
    float_image = np.full((2, 2, 3), 0.5, dtype=np.float32)
    output_layer = _make_output_layer(float_image, output_color_space='sRGB', output_cctf_encoding=True)
    controller = GuiController(viewer=object(), widgets=object())
    controller._output_provenance = controller_module.OutputProvenance(film_stock='kodak_gold_200', print_paper=None)
    captured: dict[str, object] = {}
    gui_state = make_test_controller_gui_state()
    gui_state.simulation.saving_color_space = 'sRGB'
    gui_state.simulation.saving_cctf_encoding = True
    gui_state.simulation.saving_bit_depth = '16 bit'
    gui_state.simulation.saving_quality = 100
    output = tmp_path / 'scan.jxl'
    _configure_save_output(monkeypatch, controller, output_layer, gui_state, captured, dialog_result=(str(output), ''))

    controller.save_output_layer()

    import exiv2
    import imagecodecs

    decoded = imagecodecs.jpegxl_decode(output.read_bytes())
    assert decoded.dtype == np.uint16
    np.testing.assert_array_equal(decoded, np.full((2, 2, 3), 32768))
    saved = exiv2.ImageFactory.open(str(output))
    saved.readMetadata()
    assert {datum.key(): datum.toString() for datum in saved.xmpData()}['Xmp.spektrafilm.FilmStock'] == 'kodak_gold_200'
    assert captured['status'] == f'Saved output image to {output} as 16 bit JPEG XL, lossless'


def test_save_image_with_metadata_builds_the_metadata_request(tmp_path) -> None:
    output = tmp_path / 'output.jpeg'
    provenance = controller_module.OutputProvenance(film_stock='kodak_gold_200', print_paper=None)

    warnings = controller_module.save_image_with_metadata(
        str(output),
        np.full((2, 2, 3), 0.5, dtype=np.float32),
        provenance=provenance,
        color_space='sRGB',
        cctf_encoded=True,
        save_image=controller_module.save_image,
    )

    assert warnings == []
    import exiv2

    saved = exiv2.ImageFactory.open(str(output))
    saved.readMetadata()
    recorded = {datum.key(): datum.toString() for datum in saved.xmpData()}
    assert recorded['Xmp.spektrafilm.FilmStock'] == 'kodak_gold_200'
    assert 'Xmp.spektrafilm.PrintPaper' not in recorded


@pytest.mark.parametrize(
    ('image_data', 'padding_pixels', 'expected_shape', 'expected_center', 'expected_corner'),
    [
        (
            np.array([[[0.0, 0.5, 1.0]]], dtype=np.float32),
            0.0,
            (1, 1, 3),
            np.array([0, 127, 255], dtype=np.uint8),
            None,
        ),
        (
            np.array([[[0.25, 0.5, 0.75]]], dtype=np.float32),
            1.0,
            (1, 1, 3),
            np.array([63, 127, 191], dtype=np.uint8),
            None,
        ),
    ],
    ids=['simple-preview', 'padding-ignored'],
)
def test_prepare_output_display_image_without_transform(
    image_data: np.ndarray,
    padding_pixels: float,
    expected_shape: tuple[int, int, int],
    expected_center: np.ndarray,
    expected_corner: np.ndarray | None,
) -> None:
    controller = GuiController(viewer=object(), widgets=object())

    preview, status = controller._prepare_output_display_image(
        image_data,
        output_color_space='sRGB',
        use_display_transform=False,
        padding_pixels=padding_pixels,
    )

    _assert_preview_conversion(
        preview,
        status,
        expected_shape=expected_shape,
        expected_status='Display transform: disabled',
        expected_center=expected_center,
        expected_corner=expected_corner,
    )


def test_prepare_output_display_image_uses_imagecms_transform(monkeypatch) -> None:
    controller = GuiController(viewer=object(), widgets=object())
    image_data = np.array([[[0.2, 0.4, 0.6]]], dtype=np.float32)
    captured: dict[str, object] = {}

    class FakePILImage:
        def __init__(self, array: np.ndarray):
            self.array = array

    monkeypatch.setattr(controller_module.ImageCms, 'get_display_profile', lambda: object())
    monkeypatch.setattr(controller_module.ImageCms, 'getProfileName', lambda profile: 'Studio Display ICC\x00')
    monkeypatch.setattr(controller_module.colour, 'RGB_to_RGB', lambda *args, **kwargs: np.full((1, 1, 3), 0.5, dtype=np.float32))
    monkeypatch.setattr(controller_module.ImageCms, 'createProfile', lambda name: f'profile:{name}')
    monkeypatch.setattr(
        controller_module.PILImage,
        'fromarray',
        lambda array, mode='RGB': captured.setdefault('source_image', FakePILImage(array.copy())),
    )

    def fake_profile_to_profile(source_image, source_profile, display_profile, outputMode='RGB'):
        captured['profile_to_profile'] = {
            'source_profile': source_profile,
            'display_profile': display_profile,
            'output_mode': outputMode,
            'image_data': source_image.array.copy(),
        }
        return np.full((1, 1, 3), 64, dtype=np.uint8)

    monkeypatch.setattr(controller_module.ImageCms, 'profileToProfile', fake_profile_to_profile)

    preview, status = controller._prepare_output_display_image(
        image_data,
        output_color_space='Display P3',
        use_display_transform=True,
    )

    np.testing.assert_array_equal(preview, np.full((1, 1, 3), 64, dtype=np.uint8))
    assert status == 'Display transform: active (Studio Display ICC)'
    assert captured['profile_to_profile']['source_profile'] == 'profile:sRGB'
    assert captured['profile_to_profile']['output_mode'] == 'RGB'
    np.testing.assert_array_equal(captured['profile_to_profile']['image_data'], np.full((1, 1, 3), 127, dtype=np.uint8))


def test_prepare_output_display_image_reports_missing_display_profile(monkeypatch) -> None:
    controller = GuiController(viewer=object(), widgets=object())
    image_data = np.array([[[0.2, 0.4, 0.6]]], dtype=np.float32)

    monkeypatch.setattr(controller_module.ImageCms, 'get_display_profile', lambda: None)

    preview, status = controller._prepare_output_display_image(
        image_data,
        output_color_space='Display P3',
        use_display_transform=True,
    )

    _assert_fallback_preview(preview, status, expected_status='Display transform: no display profile, using raw preview')


def test_prepare_output_display_image_reports_transform_failure(monkeypatch) -> None:
    controller = GuiController(viewer=object(), widgets=object())
    image_data = np.array([[[0.2, 0.4, 0.6]]], dtype=np.float32)

    monkeypatch.setattr(controller_module.ImageCms, 'get_display_profile', lambda: object())
    monkeypatch.setattr(controller_module.colour, 'RGB_to_RGB', lambda *args, **kwargs: np.full((1, 1, 3), 0.5, dtype=np.float32))
    monkeypatch.setattr(controller_module.ImageCms, 'createProfile', lambda name: f'profile:{name}')
    monkeypatch.setattr(controller_module.PILImage, 'fromarray', lambda array, mode='RGB': object())

    def raise_transform_error(*args, **kwargs):
        raise controller_module.ImageCms.PyCMSError('bad transform')

    monkeypatch.setattr(controller_module.ImageCms, 'profileToProfile', raise_transform_error)

    preview, status = controller._prepare_output_display_image(
        image_data,
        output_color_space='Display P3',
        use_display_transform=True,
    )

    _assert_fallback_preview(preview, status, expected_status='Display transform: transform failed, using raw preview')


@pytest.mark.parametrize(
    ('enabled', 'display_profile', 'profile_name', 'expected_status'),
    [
        (False, None, None, 'Display transform: disabled'),
        (True, object(), 'Adobe RGB Monitor\x00', 'Display transform: display profile found (Adobe RGB Monitor)'),
    ],
    ids=['disabled', 'profile-found'],
)
def test_report_display_transform_status_messages(
    monkeypatch,
    enabled: bool,
    display_profile: object | None,
    profile_name: str | None,
    expected_status: str,
) -> None:
    controller, _ = _make_display_transform_controller(with_toggle=False)
    captured = _capture_status(monkeypatch)

    monkeypatch.setattr(controller_module.ImageCms, 'get_display_profile', lambda: display_profile)
    if profile_name is not None:
        monkeypatch.setattr(controller_module.ImageCms, 'getProfileName', lambda profile: profile_name)

    controller.report_display_transform_status(enabled)

    assert captured['status'] == expected_status


def test_set_gray_18_canvas_enabled_updates_napari_background(monkeypatch) -> None:
    controller = GuiController(viewer=object(), widgets=object())
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        controller_module,
        'set_canvas_background',
        lambda viewer, *, gray_18_canvas: captured.setdefault('canvas', (viewer, gray_18_canvas)),
    )

    controller.set_gray_18_canvas_enabled(True)

    assert captured['canvas'] == (controller._viewer, True)


def test_report_display_transform_status_missing_profile(monkeypatch) -> None:
    controller, toggle = _make_display_transform_controller(with_toggle=True)
    captured = _capture_status(monkeypatch)

    monkeypatch.setattr(controller_module.ImageCms, 'get_display_profile', lambda: None)

    controller.report_display_transform_status(True)

    assert captured['status'] == 'Display transform unavailable: no display profile detected, disabled'
    assert toggle.checked is False


def test_sync_display_transform_availability_unchecks_when_profile_missing(monkeypatch) -> None:
    controller, toggle = _make_display_transform_controller(with_toggle=True)

    monkeypatch.setattr(controller_module.ImageCms, 'get_display_profile', lambda: None)

    available = controller.sync_display_transform_availability(report_status=False)

    assert available is False
    assert toggle.checked is False

class _SaveScanHarness:
    """A controller with a loaded input, driven without a thread pool or a viewer."""

    def __init__(self, monkeypatch, *, dialog_result: tuple[str, str] = ('scan.png', 'PNG (*.png)')) -> None:
        self.gui_state = make_test_controller_gui_state()
        self.gui_state.simulation.output_color_space = 'sRGB'
        self.gui_state.simulation.saving_color_space = 'sRGB'
        self.gui_state.simulation.saving_cctf_encoding = True
        self.captured: dict[str, object] = {}
        self.started: list[object] = []
        self.statuses: list[str] = []
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.layer: FakeLayer | None = None
        self.input_image = np.full((8, 12, 3), 0.25, dtype=np.float32)
        self.preview_image = np.full((2, 3, 3), 0.25, dtype=np.float32)

        simulation_section = SimpleNamespace(preview_button=None, scan_button=None, save_button=None)
        controller = GuiController(viewer=object(), widgets=SimpleNamespace(simulation=simulation_section))
        controller._current_input_image = self.input_image
        controller._current_preview_image = self.preview_image
        self.controller = controller

        def fake_set_or_add_output_layer(image, *, float_image, output_color_space, output_cctf_encoding, use_display_transform):
            self.layer = _make_output_layer(
                np.asarray(float_image),
                output_color_space=output_color_space,
                output_cctf_encoding=output_cctf_encoding,
                output_display_transform=use_display_transform,
            )

        def fake_get_save_file_name(parent, title, initial, file_filter, selected_filter):
            self.captured['dialog_shown'] = self.captured.get('dialog_shown', 0) + 1
            return dialog_result

        def fake_save_image_with_metadata(filepath, image_data, *, save_image, **metadata) -> list[str]:
            self.captured.setdefault('saves', []).append((filepath, np.asarray(image_data).copy(), metadata))
            return []

        monkeypatch.setattr(controller, '_output_layer', lambda: self.layer)
        monkeypatch.setattr(controller, '_set_or_add_output_layer', fake_set_or_add_output_layer)
        monkeypatch.setattr(controller, '_sync_white_border', lambda *, white_padding: None)
        monkeypatch.setattr(controller._thread_pool, 'start', self.started.append)
        monkeypatch.setattr(controller_module, 'collect_gui_state', lambda *, widgets: controller_module.clone_gui_state(self.gui_state))
        monkeypatch.setattr(controller_module, 'build_params_from_state', lambda state: object())
        monkeypatch.setattr(controller_module, 'dialog_parent', lambda viewer: None)
        monkeypatch.setattr(controller_module, 'set_status', lambda viewer, message, timeout_ms=5000: self.statuses.append(message))
        monkeypatch.setattr(controller_module, 'load_dialog_dir', lambda key: '')
        monkeypatch.setattr(controller_module, 'save_dialog_dir', lambda key, directory: None)
        monkeypatch.setattr(controller_module, 'load_dialog_extension', lambda key: '')
        monkeypatch.setattr(controller_module, 'save_dialog_extension', lambda key, extension: None)
        monkeypatch.setattr(controller_module.QFileDialog, 'getSaveFileName', staticmethod(fake_get_save_file_name))
        monkeypatch.setattr(controller_module, 'save_image_with_metadata', fake_save_image_with_metadata)
        monkeypatch.setattr(
            controller_module.QMessageBox,
            'warning',
            staticmethod(lambda parent, title, message: self.warnings.append(message)),
        )
        monkeypatch.setattr(
            controller_module.QMessageBox,
            'critical',
            staticmethod(lambda parent, title, message: self.errors.append(message)),
        )

    @property
    def saves(self) -> list[tuple[str, np.ndarray, dict[str, object]]]:
        return self.captured.get('saves', [])

    def finish_simulation(self, mode_label: str, value: float) -> None:
        """Deliver the result of the simulation that was started last."""
        shape = self.input_image.shape if mode_label == 'Scan' else self.preview_image.shape
        self.controller._on_simulation_finished(
            controller_module.SimulationResult(
                mode_label=mode_label,
                display_image=np.zeros(shape, dtype=np.uint8),
                float_image=np.full(shape, value, dtype=np.float32),
                output_color_space='sRGB',
                use_display_transform=False,
                status_message='',
            )
        )

    def run_preview(self, value: float = 0.5) -> None:
        self.controller.run_preview()
        self.finish_simulation('Preview', value)

    def run_scan(self, value: float = 0.5) -> None:
        self.controller.run_scan()
        self.finish_simulation('Scan', value)

    def started_requests(self) -> list[object]:
        return [worker._request for worker in self.started]


def test_saving_a_preview_scans_at_full_resolution_first(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)
    harness.run_preview(0.5)
    harness.started.clear()
    harness.statuses.clear()

    harness.controller.save_output_layer()

    # The file is asked for first, then the full-resolution input is scanned.
    assert harness.captured['dialog_shown'] == 1
    assert [request.mode_label for request in harness.started_requests()] == ['Scan']
    assert harness.started_requests()[0].image.shape == harness.input_image.shape
    assert harness.saves == []
    assert harness.statuses[-1] == 'Scanning at full resolution before saving...'

    harness.finish_simulation('Scan', 0.75)

    assert len(harness.saves) == 1
    saved_path, saved_image, _metadata = harness.saves[0]
    assert saved_path == 'scan.png'
    assert saved_image.shape == harness.input_image.shape
    np.testing.assert_allclose(saved_image, 0.75)
    assert harness.statuses[-1] == 'Saved output image to scan.png as 8 bit PNG'
    assert harness.controller._pending_save is None


def test_saving_before_any_simulation_scans_first(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)

    harness.controller.save_output_layer()
    harness.finish_simulation('Scan', 0.75)

    assert harness.warnings == []
    assert [request.mode_label for request in harness.started_requests()] == ['Scan']
    np.testing.assert_allclose(harness.saves[0][1], 0.75)


def test_saving_an_up_to_date_scan_does_not_scan_again(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)
    harness.run_scan(0.6)
    harness.started.clear()

    harness.controller.save_output_layer()

    assert harness.started == []
    assert len(harness.saves) == 1
    np.testing.assert_allclose(harness.saves[0][1], 0.6)
    assert harness.statuses[-1] == 'Saved output image to scan.png as 8 bit PNG'


@pytest.mark.parametrize(
    ('section', 'field', 'value'),
    [
        ('simulation', 'exposure_compensation_ev', 1.5),
        ('simulation', 'film_stock', 'kodak_portra_400'),
        ('simulation', 'scan_film', True),
        ('simulation', 'output_color_space', 'Display P3'),
        ('simulation', 'scan_unsharp_mask', (1.0, 2.0)),
        ('grain', 'active', None),
        ('halation', 'active', None),
        ('input_image', 'crop', None),
        ('input_image', 'upscale_factor', 2.0),
        ('display', 'gpu_acceleration', None),
    ],
)
def test_saving_scans_again_after_a_setting_that_changes_the_image(monkeypatch, section: str, field: str, value) -> None:
    harness = _SaveScanHarness(monkeypatch)
    harness.run_scan(0.6)
    harness.started.clear()
    state_section = getattr(harness.gui_state, section)
    # ``None`` flips a checkbox.
    setattr(state_section, field, (not getattr(state_section, field)) if value is None else value)

    harness.controller.save_output_layer()

    assert [request.mode_label for request in harness.started_requests()] == ['Scan']
    assert harness.saves == []
    harness.finish_simulation('Scan', 0.9)
    np.testing.assert_allclose(harness.saves[0][1], 0.9)


@pytest.mark.parametrize(
    ('section', 'field', 'value'),
    [
        ('simulation', 'saving_cctf_encoding', False),
        ('simulation', 'saving_bit_depth', '16 bit'),
        ('simulation', 'saving_quality', 50),
        ('simulation', 'auto_preview', None),
        ('display', 'use_display_transform', None),
        ('display', 'gray_18_canvas', None),
        ('display', 'white_padding', 0.2),
        ('display', 'output_interpolation', 'nearest'),
    ],
)
def test_saving_keeps_the_scan_after_a_setting_that_leaves_the_image_alone(monkeypatch, section: str, field: str, value) -> None:
    harness = _SaveScanHarness(monkeypatch)
    harness.run_scan(0.6)
    harness.started.clear()
    state_section = getattr(harness.gui_state, section)
    setattr(state_section, field, (not getattr(state_section, field)) if value is None else value)
    monkeypatch.setattr(controller_module.colour, 'RGB_to_RGB', lambda image_data, *args, **kwargs: image_data)

    harness.controller.save_output_layer()

    assert harness.started == []
    assert len(harness.saves) == 1
    np.testing.assert_allclose(harness.saves[0][1], 0.6)


def test_saving_applies_a_changed_saving_colour_space_to_the_existing_scan(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)
    harness.run_scan(0.6)
    harness.started.clear()
    harness.gui_state.simulation.saving_color_space = 'Display P3'
    conversions: list[tuple[str, str]] = []

    def fake_rgb_to_rgb(image_data, input_color_space, output_color_space, **kwargs):
        conversions.append((input_color_space, output_color_space))
        return image_data + 0.1

    monkeypatch.setattr(controller_module.colour, 'RGB_to_RGB', fake_rgb_to_rgb)

    harness.controller.save_output_layer()

    assert harness.started == []
    assert conversions == [('sRGB', 'Display P3')]
    np.testing.assert_allclose(harness.saves[0][1], 0.7)
    assert harness.saves[0][2]['color_space'] == 'Display P3'


def test_a_preview_after_a_scan_means_saving_scans_again(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)
    harness.run_scan(0.6)
    harness.run_preview(0.5)
    harness.started.clear()

    harness.controller.save_output_layer()

    assert [request.mode_label for request in harness.started_requests()] == ['Scan']
    assert harness.saves == []


def _stub_preview_cache(monkeypatch, controller: GuiController) -> None:
    monkeypatch.setattr(controller, '_resize_for_preview', lambda image, *, max_size: image[:2, :3])
    monkeypatch.setattr(
        controller,
        '_prepare_input_color_preview_image',
        lambda image, *, input_color_space, apply_cctf_decoding: image,
    )
    monkeypatch.setattr(controller, '_layers', SimpleNamespace(set_or_add_input_preview_layer=lambda *args, **kwargs: None))


def test_loading_another_input_means_saving_scans_again(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)
    harness.run_scan(0.6)
    harness.started.clear()
    _stub_preview_cache(monkeypatch, harness.controller)
    new_input = np.full((8, 12, 3), 0.4, dtype=np.float32)

    harness.controller._update_preview_cache(new_input, home_input_stack=False, hide_output=True)
    harness.controller.save_output_layer()

    assert [request.mode_label for request in harness.started_requests()] == ['Scan']
    assert harness.started_requests()[0].image is not harness.input_image
    np.testing.assert_allclose(harness.started_requests()[0].image, 0.4)
    assert harness.saves == []


def test_refreshing_the_preview_of_the_same_input_keeps_the_scan(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)
    harness.run_scan(0.6)
    harness.started.clear()
    _stub_preview_cache(monkeypatch, harness.controller)

    harness.controller.refresh_preview_cache()
    harness.controller.save_output_layer()

    assert harness.started == []
    assert len(harness.saves) == 1


def test_an_input_replaced_during_a_scan_is_not_treated_as_scanned(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)
    _stub_preview_cache(monkeypatch, harness.controller)

    harness.controller.run_scan()
    harness.controller._update_preview_cache(np.full((8, 12, 3), 0.4, dtype=np.float32), home_input_stack=False, hide_output=True)
    harness.finish_simulation('Scan', 0.6)
    harness.started.clear()
    harness.controller.save_output_layer()

    assert [request.mode_label for request in harness.started_requests()] == ['Scan']
    assert harness.saves == []


def test_reapplying_profile_defaults_means_saving_scans_again(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)
    harness.run_scan(0.6)
    harness.started.clear()
    monkeypatch.setattr(controller_module, 'digest_after_selection', lambda params: params)
    monkeypatch.setattr(controller_module, 'gui_state_from_params', lambda params, *, film_stock, print_paper: object())
    monkeypatch.setattr(harness.controller, '_apply_profile_sync_state', lambda synced_state: None)

    harness.controller.apply_profile_defaults(harness.gui_state.simulation.film_stock)
    harness.controller.save_output_layer()

    assert [request.mode_label for request in harness.started_requests()] == ['Scan']


def test_cancelling_the_save_dialog_does_not_scan(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch, dialog_result=('', ''))
    harness.run_preview(0.5)
    harness.started.clear()

    harness.controller.save_output_layer()

    assert harness.started == []
    assert harness.saves == []
    assert harness.controller._pending_save is None


def test_saving_without_an_input_image_asks_for_one(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)
    harness.controller._current_input_image = None

    harness.controller.save_output_layer()

    assert harness.warnings == ['Load an input image before saving.']
    assert 'dialog_shown' not in harness.captured
    assert harness.started == []


def test_saving_while_a_simulation_runs_is_refused(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)
    harness.controller.run_preview()

    harness.controller.save_output_layer()

    assert harness.statuses[-1] == 'Simulation already running'
    assert 'dialog_shown' not in harness.captured
    assert len(harness.started) == 1


def test_a_failed_scan_saves_nothing(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)
    harness.run_preview(0.5)

    harness.controller.save_output_layer()
    harness.controller._on_simulation_failed('RuntimeError: out of memory')

    assert harness.saves == []
    assert harness.errors == ['Simulation failed.\n\nRuntimeError: out of memory']
    assert harness.statuses[-1] == 'Scan failed, output not saved'
    assert harness.controller._pending_save is None

    # The next scan is an ordinary one: it does not save.
    harness.run_scan(0.6)
    assert harness.saves == []


def test_a_failed_scan_that_was_not_for_saving_reports_only_the_failure(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)

    harness.controller.run_scan()
    harness.controller._on_simulation_failed('RuntimeError: boom')

    assert harness.statuses[-1] == 'Scan failed'


def test_the_save_uses_the_saving_settings_chosen_when_save_was_pressed(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)
    harness.gui_state.simulation.saving_bit_depth = '16 bit'
    harness.run_preview(0.5)

    harness.controller.save_output_layer()
    harness.gui_state.simulation.saving_bit_depth = '8 bit'
    harness.gui_state.simulation.saving_quality = 10
    harness.finish_simulation('Scan', 0.75)

    assert harness.saves[0][2]['bit_depth'] == 16
    assert harness.saves[0][2]['quality'] == 98
    assert harness.statuses[-1] == 'Saved output image to scan.png as 16 bit PNG'


def test_an_ordinary_scan_reports_completion_and_does_not_save(monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)

    harness.run_scan(0.6)

    assert harness.saves == []
    assert harness.statuses[-1] == 'Scan completed. '


def test_a_preview_of_a_small_input_is_still_not_a_scan(monkeypatch) -> None:
    # An input no larger than the preview size is previewed at full size, but
    # a preview leaves out grain and other effects of the scan.
    harness = _SaveScanHarness(monkeypatch)
    harness.preview_image = harness.input_image
    harness.controller._current_preview_image = harness.input_image
    harness.run_preview(0.5)
    harness.started.clear()

    harness.controller.save_output_layer()

    assert [request.mode_label for request in harness.started_requests()] == ['Scan']
    assert harness.saves == []
