import colour
import imagecodecs
import numpy as np
import OpenImageIO as oiio
import pytest

from spektrafilm.utils.io import (
    OUTPUT_FORMATS,
    describe_output,
    load_image_oiio,
    output_bit_depth,
    save_image,
    save_image_oiio,
)

_EXTENSIONS = [extension for output_format in OUTPUT_FORMATS for extension in output_format.extensions]
_LOSSLESS_EXTENSIONS = ['png', 'tif', 'tiff', 'exr', 'jxl']


def _smooth_image(height: int = 48, width: int = 72) -> np.ndarray:
    rows, columns = np.mgrid[0:height, 0:width]
    return np.stack(
        [
            0.2 + 0.6 * columns / width,
            0.2 + 0.6 * rows / height,
            0.5 + 0.3 * np.sin(columns / 9.0) * np.cos(rows / 7.0),
        ],
        axis=-1,
    )


def _photo_like_image(height: int = 48, width: int = 72) -> np.ndarray:
    """A smooth image with a little noise, in [0, 1]."""
    image = _smooth_image(height, width)
    return image + np.random.default_rng(0).normal(0.0, 0.01, image.shape)


def _stored(path) -> np.ndarray:
    """Read the samples of a saved file as they are stored."""
    if path.suffix == '.jxl':
        return imagecodecs.jpegxl_decode(path.read_bytes())
    image_input = oiio.ImageInput.open(str(path))
    try:
        return image_input.read_image(image_input.spec().format)
    finally:
        image_input.close()


def _as_float(samples: np.ndarray) -> np.ndarray:
    if samples.dtype.kind == 'u':
        return samples / np.iinfo(samples.dtype).max
    return samples.astype(np.float64)


_STORED_TYPES = {
    ('jpeg', 8): np.uint8, ('jpeg', 16): np.uint8, ('jpeg', 32): np.uint8,
    ('jpg', 8): np.uint8, ('jpg', 16): np.uint8, ('jpg', 32): np.uint8,
    ('png', 8): np.uint8, ('png', 16): np.uint16, ('png', 32): np.uint16,
    ('tif', 8): np.uint8, ('tif', 16): np.uint16, ('tif', 32): np.float32,
    ('tiff', 8): np.uint8, ('tiff', 16): np.uint16, ('tiff', 32): np.float32,
    ('exr', 8): np.float16, ('exr', 16): np.float16, ('exr', 32): np.float32,
    ('jxl', 8): np.uint8, ('jxl', 16): np.uint16, ('jxl', 32): np.float32,
}


@pytest.mark.parametrize(('extension', 'bit_depth'), sorted(_STORED_TYPES))
def test_each_format_stores_the_nearest_bit_depth_it_can(tmp_path, extension, bit_depth):
    path = tmp_path / f'image.{extension}'

    save_image(str(path), _photo_like_image(), bit_depth=bit_depth)

    stored = _stored(path)
    assert stored.dtype == _STORED_TYPES[extension, bit_depth]
    assert stored.shape == (48, 72, 3)
    stored_bits = stored.dtype.itemsize * 8
    assert output_bit_depth(str(path), bit_depth) == stored_bits
    assert describe_output(str(path), bit_depth).startswith(f'{stored_bits} bit ')


@pytest.mark.parametrize(
    ('extension', 'expected_type'),
    [('jpeg', np.uint8), ('png', np.uint8), ('tif', np.uint8), ('exr', np.float32), ('jxl', np.uint8)],
)
def test_bit_depth_defaults_to_8_bit_and_to_float_for_exr(tmp_path, extension, expected_type):
    path = tmp_path / f'image.{extension}'

    save_image(str(path), _photo_like_image())

    assert _stored(path).dtype == expected_type


@pytest.mark.parametrize('extension', _LOSSLESS_EXTENSIONS)
@pytest.mark.parametrize('bit_depth', [8, 16, 32])
def test_lossless_formats_keep_the_image_to_the_precision_of_the_bit_depth(tmp_path, extension, bit_depth):
    image = np.clip(_photo_like_image(), 0.0, 1.0)
    path = tmp_path / f'image.{extension}'

    save_image(str(path), image, bit_depth=bit_depth)

    stored = _stored(path)
    if stored.dtype.kind == 'u':
        tolerance = 0.5 / np.iinfo(stored.dtype).max
    else:
        tolerance = 4 * float(np.finfo(stored.dtype).eps)
    np.testing.assert_allclose(_as_float(stored), image, atol=tolerance * 1.001, rtol=0)


@pytest.mark.parametrize('extension', ['jpeg', 'png', 'tif', 'jxl'])
@pytest.mark.parametrize(
    ('pixel', 'expected'),
    [
        # 0.5 is nearer to level 128 than to 127; values outside [0, 1] are clipped.
        ([0.5, 1.7, -0.3], [128, 255, 0]),
        # Undefined values are written as black.
        ([np.nan, 1.7, 0.5], [0, 255, 128]),
    ],
)
def test_integer_samples_are_rounded_clipped_and_defined(tmp_path, extension, pixel, expected):
    path = tmp_path / f'image.{extension}'

    save_image(str(path), np.full((8, 8, 3), pixel), bit_depth=8, quality=100)

    # JPEG is allowed its compression error.
    tolerance = 2 if extension == 'jpeg' else 0
    assert np.abs(_stored(path).astype(int) - expected).max() <= tolerance


@pytest.mark.parametrize(('extension', 'bit_depth'), [('tif', 32), ('exr', 32), ('exr', 16), ('jxl', 32)])
def test_float_formats_keep_values_outside_the_display_range(tmp_path, extension, bit_depth):
    image = np.full((4, 4, 3), [1.5, -0.25, 0.5])
    path = tmp_path / f'image.{extension}'

    save_image(str(path), image, bit_depth=bit_depth)

    np.testing.assert_allclose(_stored(path), image, atol=1e-6)


@pytest.mark.parametrize('extension', ['png', 'tif'])
def test_16_bit_files_load_back_through_the_image_loader(tmp_path, extension):
    image = np.clip(_photo_like_image(), 0.0, 1.0)
    path = tmp_path / f'image.{extension}'

    save_image(str(path), image, bit_depth=16)

    np.testing.assert_allclose(load_image_oiio(str(path)), image, atol=1e-5)


def test_jpeg_quality_trades_file_size_for_accuracy(tmp_path):
    image = np.clip(_photo_like_image(96, 144), 0.0, 1.0)
    sizes = []
    errors = []
    for quality in (10, 50, 90, 100):
        path = tmp_path / f'quality_{quality}.jpeg'
        save_image(str(path), image, quality=quality)
        sizes.append(path.stat().st_size)
        errors.append(float(np.sqrt(np.mean((_as_float(_stored(path)) - image) ** 2))))

    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes)
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 0.01


def test_jpeg_quality_defaults_to_98(tmp_path):
    image = _photo_like_image()
    save_image(str(tmp_path / 'default.jpeg'), image)
    save_image(str(tmp_path / 'explicit.jpeg'), image, quality=98)
    save_image(str(tmp_path / 'lower.jpeg'), image, quality=97)

    assert (tmp_path / 'default.jpeg').read_bytes() == (tmp_path / 'explicit.jpeg').read_bytes()
    assert (tmp_path / 'default.jpeg').read_bytes() != (tmp_path / 'lower.jpeg').read_bytes()


@pytest.mark.parametrize('bit_depth', [8, 16, 32])
def test_jpeg_xl_is_lossless_at_quality_100_and_by_default(tmp_path, bit_depth):
    image = np.clip(_photo_like_image(), 0.0, 1.0)
    save_image(str(tmp_path / 'default.jxl'), image, bit_depth=bit_depth)
    save_image(str(tmp_path / 'lossless.jxl'), image, bit_depth=bit_depth, quality=100)
    save_image(str(tmp_path / 'lossy.jxl'), image, bit_depth=bit_depth, quality=99)

    lossless = _stored(tmp_path / 'lossless.jxl')
    np.testing.assert_array_equal(_stored(tmp_path / 'default.jxl'), lossless)
    assert not np.array_equal(_stored(tmp_path / 'lossy.jxl'), lossless)
    assert (tmp_path / 'lossy.jxl').stat().st_size < (tmp_path / 'lossless.jxl').stat().st_size


def test_jpeg_xl_quality_trades_file_size_for_accuracy(tmp_path):
    image = np.clip(_photo_like_image(96, 144), 0.0, 1.0)
    sizes = []
    errors = []
    for quality in (10, 50, 90, 99):
        path = tmp_path / f'quality_{quality}.jxl'
        save_image(str(path), image, bit_depth=16, quality=quality)
        sizes.append(path.stat().st_size)
        errors.append(float(np.sqrt(np.mean((_as_float(_stored(path)) - image) ** 2))))

    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes)
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 0.01


def _decode_jpeg_xl_as_linear_srgb(path) -> np.ndarray:
    """Let the decoder convert from the colour encoding the file declares."""
    return imagecodecs.jpegxl_decode(path.read_bytes(), primaries='SRGB', whitepoint='D65', transfer='LINEAR')


@pytest.mark.parametrize(
    ('color_space', 'cctf_encoded'),
    [
        ('sRGB', True),
        ('sRGB', False),
        ('Display P3', True),
        ('Display P3', False),
        ('DCI-P3', True),
        ('DCI-P3', False),
        ('ITU-R BT.2020', True),
        ('ITU-R BT.2020', False),
    ],
)
def test_jpeg_xl_declares_the_colour_encoding_of_the_image(tmp_path, color_space, cctf_encoded):
    # Colours inside sRGB, expressed in the saving colour space.
    linear_srgb = _smooth_image()
    image = colour.RGB_to_RGB(
        linear_srgb,
        'sRGB',
        color_space,
        apply_cctf_decoding=False,
        apply_cctf_encoding=cctf_encoded,
        chromatic_adaptation_transform='Bradford',
    )
    path = tmp_path / 'image.jxl'

    # Only lossy files are converted by the decoder.
    save_image(str(path), image, bit_depth=32, quality=99, color_space=color_space, cctf_encoded=cctf_encoded)

    # A wrong transfer function or wrong primaries would be off by 0.08 or more.
    np.testing.assert_allclose(_decode_jpeg_xl_as_linear_srgb(path), linear_srgb, atol=0.03)


def test_jpeg_xl_tags_colour_spaces_it_cannot_name_as_srgb(tmp_path):
    image = np.clip(_photo_like_image(), 0.0, 1.0)
    save_image(str(tmp_path / 'prophoto.jxl'), image, bit_depth=16, quality=99, color_space='ProPhoto RGB')
    save_image(str(tmp_path / 'srgb.jxl'), image, bit_depth=16, quality=99, color_space='sRGB')

    assert (tmp_path / 'prophoto.jxl').read_bytes() == (tmp_path / 'srgb.jxl').read_bytes()


@pytest.mark.parametrize(
    ('filename', 'bit_depth', 'quality', 'expected'),
    [
        ('a.jpeg', 16, 90, '8 bit JPEG, quality 90'),
        ('a.JPG', None, None, '8 bit JPEG'),
        ('a.png', 32, 90, '16 bit PNG'),
        ('a.tif', 32, None, '32 bit float TIFF'),
        ('a.tiff', 16, None, '16 bit TIFF'),
        ('a.exr', 8, None, '16 bit float OpenEXR'),
        ('a.exr', None, None, '32 bit float OpenEXR'),
        ('a.jxl', 16, 90, '16 bit JPEG XL, quality 90'),
        ('a.jxl', 8, 100, '8 bit JPEG XL, lossless'),
        ('a.jxl', 32, None, '32 bit float JPEG XL, lossless'),
    ],
)
def test_describe_output_names_what_is_written(filename, bit_depth, quality, expected):
    assert describe_output(filename, bit_depth, quality) == expected


@pytest.mark.parametrize('quality', [0, 101, -5])
@pytest.mark.parametrize('extension', ['jpeg', 'jxl'])
def test_quality_outside_1_to_100_is_rejected(tmp_path, extension, quality):
    with pytest.raises(ValueError, match='Quality must be between 1 and 100'):
        save_image(str(tmp_path / f'image.{extension}'), _photo_like_image(), quality=quality)


def test_unsupported_extensions_are_rejected(tmp_path):
    with pytest.raises(ValueError, match='Unsupported file extension: bmp'):
        save_image(str(tmp_path / 'image.bmp'), _photo_like_image())
    with pytest.raises(ValueError, match='JPEG XL'):
        save_image_oiio(str(tmp_path / 'image.jxl'), _photo_like_image())


def test_every_output_format_has_a_writer(tmp_path):
    for extension in _EXTENSIONS:
        path = tmp_path / f'image.{extension}'
        save_image(str(path), _photo_like_image())
        assert path.stat().st_size > 0
