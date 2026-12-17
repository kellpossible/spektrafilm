import numpy as np
import pytest
import rawpy
import tifffile

from spektrafilm.utils import jpeg_xl_dng

_STD_A = 17
_D65 = 21

# XYZ to camera matrices in the style of a phone camera profile.
_COLOR_MATRIX_STD_A = np.array(
    [
        [1.2857, -0.5443, -0.2562],
        [-0.4145, 1.4385, 0.0584],
        [-0.0005, 0.1444, 0.6354],
    ]
)
_COLOR_MATRIX_D65 = np.array(
    [
        [0.9252, -0.2897, -0.1309],
        [-0.4139, 1.2602, 0.1256],
        [-0.0676, 0.2072, 0.4533],
    ]
)


def _rationals(values, denominator: int = 100000) -> tuple[int, ...]:
    flat = []
    for value in np.asarray(values, dtype=np.float64).ravel():
        flat.extend((int(round(value * denominator)), denominator))
    return tuple(flat)


def _write_dng(
    path,
    stored: np.ndarray,
    *,
    jpeg_xl: bool,
    orientation: int = 1,
    as_shot_neutral=(0.52, 1.0, 0.68),
    analog_balance=(1.0, 1.0, 1.0),
    linearization_table: np.ndarray | None = None,
    white_level: int = 65535,
    photometric: str = 'linear_raw',
) -> None:
    """Write a DNG laid out like iPhone ProRAW: preview in IFD0, raw in a SubIFD."""
    main_tags = [
        (274, 3, 1, orientation, True),
        (50706, 1, 4, (1, 7, 0, 0) if jpeg_xl else (1, 4, 0, 0), True),
        (50707, 1, 4, (1, 7, 0, 0) if jpeg_xl else (1, 1, 0, 0), True),
        (50708, 2, 0, 'Spektrafilm Test Camera', True),
        (50721, 10, 9, _rationals(_COLOR_MATRIX_STD_A), True),
        (50722, 10, 9, _rationals(_COLOR_MATRIX_D65), True),
        (50727, 5, 3, _rationals(analog_balance), True),
        (50778, 3, 1, _STD_A, True),
        (50779, 3, 1, _D65, True),
    ]
    if as_shot_neutral is not None:
        main_tags.append((50728, 5, 3, _rationals(as_shot_neutral), True))

    raw_tags = [(50717, 4, 1, white_level, True)]
    if linearization_table is not None:
        raw_tags.append((50712, 3, len(linearization_table), tuple(int(v) for v in linearization_table), True))

    preview = np.zeros((4, 4, 3), dtype=np.uint8)
    with tifffile.TiffWriter(path) as writer:
        writer.write(preview, photometric='rgb', subfiletype=1, subifds=1, extratags=main_tags, metadata=None)
        writer.write(
            stored,
            photometric=photometric,
            subfiletype=0,
            compression='jpegxl_dng' if jpeg_xl else None,
            compressionargs={'lossless': True} if jpeg_xl else None,
            extratags=raw_tags,
            metadata=None,
        )


def _libraw_render(path, *, use_camera_wb: bool) -> np.ndarray:
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            output_color=rawpy.ColorSpace.ACES,
            output_bps=16,
            no_auto_bright=True,
            gamma=(1, 1),
            use_camera_wb=use_camera_wb,
        )
    return rgb.astype(np.float32) / np.float32(65535.0)


def _random_stored_image(shape=(48, 64), maximum: int = 65535, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    stored = rng.integers(0, maximum + 1, size=(*shape, 3), dtype=np.uint16)
    # Keep one saturated pixel so LibRaw does not rescale to the data maximum.
    stored[0, 0] = maximum
    return stored


def test_libraw_cannot_read_the_jpeg_xl_test_file(tmp_path):
    # Guards the premise of the fallback: if this starts passing through LibRaw,
    # the fallback decoder is no longer needed.
    path = tmp_path / 'jpeg_xl.dng'
    _write_dng(path, _random_stored_image(), jpeg_xl=True)

    with pytest.raises(rawpy.LibRawError):
        _libraw_render(path, use_camera_wb=True)


@pytest.mark.parametrize('use_camera_wb', [True, False], ids=['as-shot', 'daylight'])
@pytest.mark.parametrize('orientation', [1, 2, 3, 4, 5, 6, 7, 8])
def test_matches_libraw_render_of_the_same_image(tmp_path, orientation, use_camera_wb):
    stored = _random_stored_image()
    jpeg_xl_path = tmp_path / 'jpeg_xl.dng'
    plain_path = tmp_path / 'plain.dng'
    _write_dng(jpeg_xl_path, stored, jpeg_xl=True, orientation=orientation)
    _write_dng(plain_path, stored, jpeg_xl=False, orientation=orientation)

    result = jpeg_xl_dng.load_jpeg_xl_dng(jpeg_xl_path, use_camera_wb=use_camera_wb)
    expected = _libraw_render(plain_path, use_camera_wb=use_camera_wb)

    assert result.dtype == np.float32
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, atol=1e-3)


def test_matches_libraw_with_linearization_table_and_analog_balance(tmp_path):
    # ProRAW stores 10-bit values expanded by a table, with white balance
    # already applied and recorded in AnalogBalance.
    table = np.round(65535.0 * (np.arange(1024) / 1023.0) ** 2.0).astype(np.uint16)
    stored = _random_stored_image(maximum=1023, seed=1)
    kwargs = {
        'linearization_table': table,
        'as_shot_neutral': (1.0, 1.0, 1.0),
        'analog_balance': (1.959, 1.0, 1.66),
    }
    jpeg_xl_path = tmp_path / 'jpeg_xl.dng'
    plain_path = tmp_path / 'plain.dng'
    _write_dng(jpeg_xl_path, stored, jpeg_xl=True, **kwargs)
    _write_dng(plain_path, stored, jpeg_xl=False, **kwargs)

    for use_camera_wb in (True, False):
        result = jpeg_xl_dng.load_jpeg_xl_dng(jpeg_xl_path, use_camera_wb=use_camera_wb)
        expected = _libraw_render(plain_path, use_camera_wb=use_camera_wb)
        np.testing.assert_allclose(result, expected, atol=1e-3)


def test_as_shot_neutral_renders_neutral(tmp_path):
    neutral = np.array([0.52, 1.0, 0.68])
    stored = np.empty((8, 8, 3), dtype=np.uint16)
    stored[...] = np.round(neutral * 0.5 * 65535.0)
    path = tmp_path / 'jpeg_xl.dng'
    _write_dng(path, stored, jpeg_xl=True, as_shot_neutral=neutral)

    result = jpeg_xl_dng.load_jpeg_xl_dng(path, use_camera_wb=True)

    np.testing.assert_allclose(result, 0.5, atol=1e-4)


def test_missing_as_shot_neutral_falls_back_to_daylight(tmp_path):
    path = tmp_path / 'jpeg_xl.dng'
    _write_dng(path, _random_stored_image(), jpeg_xl=True, as_shot_neutral=None)

    np.testing.assert_array_equal(
        jpeg_xl_dng.load_jpeg_xl_dng(path, use_camera_wb=True),
        jpeg_xl_dng.load_jpeg_xl_dng(path, use_camera_wb=False),
    )


def test_values_past_the_linearization_table_use_its_last_entry():
    table = np.array([0.0, 100.0, 200.0])
    stored = np.array([[[0, 1, 2], [3, 7, 65535]]], dtype=np.uint16)

    linear = jpeg_xl_dng._linearise(stored, table, None, None)

    np.testing.assert_allclose(linear, [[[0.0, 0.5, 1.0], [1.0, 1.0, 1.0]]])


def test_black_and_white_levels_scale_per_channel():
    stored = np.array([[[100, 300, 500]]], dtype=np.uint16)

    linear = jpeg_xl_dng._linearise(
        stored,
        None,
        np.array([100.0, 100.0, 100.0]),
        np.array([1100.0]),
    )

    np.testing.assert_allclose(linear, [[[0.0, 0.2, 0.4]]])


def test_mosaic_jpeg_xl_dng_is_rejected_with_a_readable_error(tmp_path):
    path = tmp_path / 'mosaic.dng'
    stored = _random_stored_image()[..., 0]
    _write_dng(path, stored, jpeg_xl=True, photometric='cfa')

    with pytest.raises(ValueError, match='mosaic'):
        jpeg_xl_dng.load_jpeg_xl_dng(path, use_camera_wb=True)


def test_dng_without_jpeg_xl_image_is_rejected(tmp_path):
    path = tmp_path / 'plain.dng'
    _write_dng(path, _random_stored_image(), jpeg_xl=False)

    with pytest.raises(ValueError, match='JPEG XL'):
        jpeg_xl_dng.load_jpeg_xl_dng(path, use_camera_wb=True)
