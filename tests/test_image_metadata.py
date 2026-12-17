import struct

import exiv2
import imagecodecs
import numpy as np
import OpenImageIO as oiio
import pytest
import tifffile

from spektrafilm.utils import image_metadata
from spektrafilm.utils.image_metadata import FilmProcess, OutputMetadata, save_image_with_metadata
from spektrafilm.utils.io import apply_orientation, save_image, save_image_oiio

_IMAGE = np.full((4, 6, 3), 0.5)
_PROCESS = FilmProcess(film_stock='kodak_gold_200', print_paper='kodak_supra_endura')


def _write_source_jpeg(path, *, user_comment: str | None = None) -> None:
    """Write a JPEG carrying the kinds of metadata a camera or editor leaves."""
    save_image_oiio(str(path), np.full((8, 8, 3), 0.25))
    thumbnail_path = path.with_name('thumbnail.jpg')
    save_image_oiio(str(thumbnail_path), np.full((2, 2, 3), 0.25))

    image = exiv2.ImageFactory.open(str(path))
    image.readMetadata()
    exif = image.exifData()
    exif['Exif.Image.Make'] = 'Test Maker'
    exif['Exif.Image.Model'] = 'Test Camera'
    exif['Exif.Image.Orientation'] = 6
    exif['Exif.Image.Software'] = 'Camera Firmware 1.0'
    exif['Exif.Photo.DateTimeOriginal'] = '2026:12:03 09:22:28'
    exif['Exif.Photo.ExposureTime'] = '1/250'
    exif['Exif.Photo.ISOSpeedRatings'] = 200
    exif['Exif.Photo.LensModel'] = 'Test Lens 50mm f/1.8'
    exif['Exif.Photo.PixelXDimension'] = 4032
    exif['Exif.Photo.PixelYDimension'] = 3024
    exif['Exif.Photo.ColorSpace'] = 1
    exif['Exif.Iop.InteroperabilityIndex'] = 'R98'
    exif['Exif.GPSInfo.GPSLatitudeRef'] = 'S'
    exif['Exif.GPSInfo.GPSLatitude'] = '41/1 1/1 13/1'
    if user_comment is not None:
        exif['Exif.Photo.UserComment'] = f'charset=Ascii {user_comment}'
    exiv2.ExifThumb(exif).setJpegThumbnail(thumbnail_path.read_bytes())

    image.iptcData()['Iptc.Application2.Keywords'] = 'beach'

    xmp = image.xmpData()
    xmp['Xmp.xmp.Rating'] = '4'
    xmp['Xmp.dc.rights'] = 'Copyright Test Photographer'
    xmp['Xmp.tiff.Orientation'] = '6'
    xmp['Xmp.tiff.ImageWidth'] = '4032'
    xmp['Xmp.crs.Exposure2012'] = '+0.50'
    image.writeMetadata()


def _write_source_dng(path) -> None:
    """Write a DNG with a preview in IFD0 and the raw image in a SubIFD."""
    tags = [
        (271, 2, 0, 'Test Maker', True),
        (274, 3, 1, 6, True),
        (50706, 1, 4, (1, 4, 0, 0), True),
        (50708, 2, 0, 'Test Unique Camera', True),
        (50721, 10, 9, (1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1), True),
        (50728, 5, 3, (1, 2, 1, 1, 2, 3), True),
    ]
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.zeros((4, 4, 3), dtype=np.uint8), photometric='rgb', subfiletype=1, subifds=1, extratags=tags, metadata=None)
        writer.write(np.zeros((8, 8, 3), dtype=np.uint16), photometric='linear_raw', subfiletype=0, metadata=None)


def _read(path):
    image = exiv2.ImageFactory.open(str(path))
    image.readMetadata()
    return image


def _exif(image, key: str) -> str | None:
    data = image.exifData()
    position = data.findKey(exiv2.ExifKey(key))
    return None if position == data.end() else position.toString()


def _xmp(image) -> dict[str, str]:
    return {datum.key(): datum.toString() for datum in image.xmpData()}


def _exr_attributes(path) -> dict[str, object]:
    image_input = oiio.ImageInput.open(str(path))
    try:
        return {attribute.name: attribute.value for attribute in image_input.spec().extra_attribs}
    finally:
        image_input.close()


@pytest.mark.parametrize('extension', ['jpeg', 'jpg', 'png', 'tif', 'tiff'])
def test_source_metadata_is_carried_into_the_saved_image(tmp_path, extension):
    source = tmp_path / 'source.jpg'
    _write_source_jpeg(source)
    output = tmp_path / f'output.{extension}'

    warnings = save_image_with_metadata(str(output), _IMAGE, OutputMetadata(source_path=str(source)))

    assert warnings == []
    saved = _read(output)
    assert _exif(saved, 'Exif.Image.Make') == 'Test Maker'
    assert _exif(saved, 'Exif.Image.Model') == 'Test Camera'
    assert _exif(saved, 'Exif.Photo.DateTimeOriginal') == '2026:12:03 09:22:28'
    assert _exif(saved, 'Exif.Photo.ExposureTime') == '1/250'
    assert _exif(saved, 'Exif.Photo.ISOSpeedRatings') == '200'
    assert _exif(saved, 'Exif.Photo.LensModel') == 'Test Lens 50mm f/1.8'
    assert _exif(saved, 'Exif.GPSInfo.GPSLatitudeRef') == 'S'
    assert _exif(saved, 'Exif.GPSInfo.GPSLatitude') == '41/1 1/1 13/1'
    assert [datum.toString() for datum in saved.iptcData()] == ['beach']
    assert _xmp(saved)['Xmp.xmp.Rating'] == '4'
    assert 'Copyright Test Photographer' in _xmp(saved)['Xmp.dc.rights']


def test_metadata_describing_the_source_pixels_is_dropped_or_corrected(tmp_path):
    source = tmp_path / 'source.jpg'
    _write_source_jpeg(source)
    assert exiv2.ExifThumb(_read(source).exifData()).mimeType() == 'image/jpeg'
    output = tmp_path / 'output.jpeg'

    save_image_with_metadata(str(output), _IMAGE, OutputMetadata(source_path=str(source)))

    saved = _read(output)
    assert exiv2.ExifThumb(saved.exifData()).mimeType() == ''
    assert _exif(saved, 'Exif.Photo.PixelXDimension') == '6'
    assert _exif(saved, 'Exif.Photo.PixelYDimension') == '4'
    assert _exif(saved, 'Exif.Image.Software') == image_metadata.software_name()
    xmp = _xmp(saved)
    assert 'Xmp.tiff.ImageWidth' not in xmp
    assert 'Xmp.crs.Exposure2012' not in xmp


def test_raw_calibration_and_sub_images_are_not_copied_from_a_dng(tmp_path):
    source = tmp_path / 'source.dng'
    _write_source_dng(source)
    source_groups = {datum.groupName() for datum in _read(source).exifData()}
    assert 'SubImage1' in source_groups
    output = tmp_path / 'output.jpeg'

    warnings = save_image_with_metadata(
        str(output),
        _IMAGE,
        OutputMetadata(source_path=str(source), source_is_oriented=True),
    )

    assert warnings == []
    saved = _read(output)
    assert _exif(saved, 'Exif.Image.Make') == 'Test Maker'
    assert _exif(saved, 'Exif.Image.UniqueCameraModel') == 'Test Unique Camera'
    assert _exif(saved, 'Exif.Image.DNGVersion') is None
    assert _exif(saved, 'Exif.Image.ColorMatrix1') is None
    assert _exif(saved, 'Exif.Image.AsShotNeutral') is None
    assert _exif(saved, 'Exif.Image.ImageWidth') is None
    assert {datum.groupName() for datum in saved.exifData()} <= {'Image', 'Photo'}


@pytest.mark.parametrize(
    ('source_is_oriented', 'expected_orientation'),
    [(True, '1'), (False, '6')],
    ids=['pixels-rotated-on-load', 'pixels-as-stored'],
)
def test_orientation_flag_follows_whether_pixels_were_rotated(tmp_path, source_is_oriented, expected_orientation):
    source = tmp_path / 'source.jpg'
    _write_source_jpeg(source)
    output = tmp_path / 'output.jpeg'

    save_image_with_metadata(
        str(output),
        _IMAGE,
        OutputMetadata(source_path=str(source), source_is_oriented=source_is_oriented),
    )

    saved = _read(output)
    assert _exif(saved, 'Exif.Image.Orientation') == expected_orientation
    assert _xmp(saved)['Xmp.tiff.Orientation'] == expected_orientation


@pytest.mark.parametrize(
    ('color_space', 'cctf_encoded', 'expected_color_space', 'expected_interoperability'),
    [
        ('sRGB', True, '1', 'R98'),
        ('sRGB', False, '65535', None),
        ('Display P3', True, '65535', None),
        ('Adobe RGB (1998)', True, '65535', 'R03'),
    ],
    ids=['srgb', 'linear-srgb', 'display-p3', 'adobe-rgb'],
)
def test_colour_space_tags_describe_the_saved_image(
    tmp_path,
    color_space,
    cctf_encoded,
    expected_color_space,
    expected_interoperability,
):
    source = tmp_path / 'source.jpg'
    _write_source_jpeg(source)
    output = tmp_path / 'output.jpeg'

    save_image_with_metadata(
        str(output),
        _IMAGE,
        OutputMetadata(source_path=str(source), color_space=color_space, cctf_encoded=cctf_encoded),
    )

    saved = _read(output)
    assert _exif(saved, 'Exif.Photo.ColorSpace') == expected_color_space
    assert _exif(saved, 'Exif.Iop.InteroperabilityIndex') == expected_interoperability


@pytest.mark.parametrize(
    ('process', 'expected_xmp', 'expected_comment'),
    [
        (
            _PROCESS,
            {'FilmStock': 'kodak_gold_200', 'PrintPaper': 'kodak_supra_endura'},
            'kodak_gold_200 film printed on kodak_supra_endura paper',
        ),
        (
            FilmProcess(film_stock='kodak_ektachrome_100', print_paper=None),
            {'FilmStock': 'kodak_ektachrome_100'},
            'kodak_ektachrome_100 film, scanned directly',
        ),
    ],
    ids=['printed', 'film-scanned'],
)
def test_film_process_is_recorded(tmp_path, process, expected_xmp, expected_comment):
    output = tmp_path / 'output.jpeg'

    warnings = save_image_with_metadata(str(output), _IMAGE, OutputMetadata(process=process))

    assert warnings == []
    saved = _read(output)
    software = image_metadata.software_name()
    recorded = {key.removeprefix('Xmp.spektrafilm.'): value for key, value in _xmp(saved).items()}
    assert recorded.pop('Version') == software.partition(' ')[2]
    assert recorded == expected_xmp
    assert _exif(saved, 'Exif.Image.Software') == software
    assert _exif(saved, 'Exif.Photo.UserComment') == f'charset=Ascii Simulated with {software}: {expected_comment}'


@pytest.mark.parametrize(
    ('source_comment', 'expect_kept'),
    [('Shot on holiday', True), ('', False)],
    ids=['photographer-comment', 'blank-comment'],
)
def test_film_process_comment_only_fills_an_empty_user_comment(tmp_path, source_comment, expect_kept):
    source = tmp_path / 'source.jpg'
    _write_source_jpeg(source, user_comment=source_comment)
    output = tmp_path / 'output.jpeg'

    save_image_with_metadata(str(output), _IMAGE, OutputMetadata(source_path=str(source), process=_PROCESS))

    comment = _exif(_read(output), 'Exif.Photo.UserComment')
    if expect_kept:
        assert comment == 'charset=Ascii Shot on holiday'
    else:
        assert 'kodak_gold_200 film printed on kodak_supra_endura paper' in comment
    assert _xmp(_read(output))['Xmp.spektrafilm.FilmStock'] == 'kodak_gold_200'


def test_exr_header_carries_source_metadata_and_film_process(tmp_path):
    source = tmp_path / 'source.jpg'
    _write_source_jpeg(source)
    output = tmp_path / 'output.exr'

    warnings = save_image_with_metadata(
        str(output),
        _IMAGE,
        OutputMetadata(source_path=str(source), source_is_oriented=True, cctf_encoded=False, process=_PROCESS),
    )

    assert warnings == []
    attributes = _exr_attributes(output)
    assert attributes['Make'] == 'Test Maker'
    assert attributes['Exif:DateTimeOriginal'] == '2026:12:03 09:22:28'
    assert attributes['ExposureTime'] == pytest.approx(1 / 250)
    assert attributes['Exif:PhotographicSensitivity'] == 200
    assert attributes['GPS:LatitudeRef'] == 'S'
    assert attributes['IPTC:Keywords'] == 'beach'
    assert attributes['Software'] == image_metadata.software_name()
    assert attributes['spektrafilm:FilmStock'] == 'kodak_gold_200'
    assert attributes['spektrafilm:PrintPaper'] == 'kodak_supra_endura'
    # The JPEG used to convert the metadata must not label the EXR as sRGB.
    assert 'srgb' not in str(attributes.get('oiio:ColorSpace', '')).lower()
    assert not any(name.startswith('jpeg:') for name in attributes)


def _gradient_image(height: int = 4, width: int = 6) -> np.ndarray:
    rows, columns = np.mgrid[0:height, 0:width]
    return np.stack([columns / width, rows / height, np.full((height, width), 0.5)], axis=-1)


def test_jpeg_xl_carries_exif_and_xmp_and_reports_the_iptc_it_cannot_store(tmp_path):
    source = tmp_path / 'source.jpg'
    _write_source_jpeg(source)
    output = tmp_path / 'output.jxl'

    warnings = save_image_with_metadata(
        str(output),
        _IMAGE,
        OutputMetadata(source_path=str(source), source_is_oriented=True, process=_PROCESS),
    )

    assert warnings == ['IPTC metadata not written: JPEG XL files cannot store it']
    saved = _read(output)
    assert _exif(saved, 'Exif.Image.Make') == 'Test Maker'
    assert _exif(saved, 'Exif.Photo.DateTimeOriginal') == '2026:12:03 09:22:28'
    assert _exif(saved, 'Exif.Photo.ExposureTime') == '1/250'
    assert _exif(saved, 'Exif.GPSInfo.GPSLatitude') == '41/1 1/1 13/1'
    assert _exif(saved, 'Exif.Image.Software') == image_metadata.software_name()
    assert _exif(saved, 'Exif.Photo.PixelXDimension') == '6'
    assert _exif(saved, 'Exif.Photo.PixelYDimension') == '4'
    assert exiv2.ExifThumb(saved.exifData()).mimeType() == ''
    xmp = _xmp(saved)
    assert xmp['Xmp.xmp.Rating'] == '4'
    assert 'Copyright Test Photographer' in xmp['Xmp.dc.rights']
    assert xmp['Xmp.spektrafilm.FilmStock'] == 'kodak_gold_200'
    assert xmp['Xmp.spektrafilm.PrintPaper'] == 'kodak_supra_endura'
    assert 'Xmp.crs.Exposure2012' not in xmp
    assert list(saved.iptcData()) == []


def _container_boxes(path) -> list[tuple[bytes, bytes]]:
    """Split a JPEG XL container into its ``(type, payload)`` boxes."""
    data = path.read_bytes()
    boxes = []
    position = 0
    while position < len(data):
        size, box_type = struct.unpack_from('>I4s', data, position)
        assert size >= 8 and position + size <= len(data)
        boxes.append((box_type, data[position + 8:position + size]))
        position += size
    return boxes


def test_jpeg_xl_metadata_is_stored_in_well_formed_container_boxes(tmp_path):
    source = tmp_path / 'source.jpg'
    _write_source_jpeg(source)
    output = tmp_path / 'output.jxl'

    save_image_with_metadata(str(output), _IMAGE, OutputMetadata(source_path=str(source), process=_PROCESS))

    boxes = _container_boxes(output)
    box_types = [box_type for box_type, _payload in boxes]
    assert box_types[:2] == [b'JXL ', b'ftyp']
    assert box_types[-2:] == [b'Exif', b'xml ']
    payloads = dict(boxes)
    # The Exif box holds the offset of the TIFF header, then the TIFF structure.
    # Readers that follow the standard, such as macOS, find nothing without it.
    assert payloads[b'Exif'][:4] == b'\x00\x00\x00\x00'
    assert payloads[b'Exif'][4:8] in (b'II*\x00', b'MM\x00*')
    assert payloads[b'xml '].startswith(b'<?xpacket')
    assert b'kodak_gold_200' in payloads[b'xml ']


def test_jpeg_xl_metadata_leaves_the_image_decodable_and_unchanged(tmp_path):
    source = tmp_path / 'source.jpg'
    _write_source_jpeg(source)
    image = _gradient_image()
    with_metadata = tmp_path / 'with_metadata.jxl'
    without_metadata = tmp_path / 'without_metadata.jxl'

    save_image_with_metadata(
        str(with_metadata),
        image,
        OutputMetadata(source_path=str(source), source_is_oriented=True, process=_PROCESS),
        bit_depth=16,
    )
    save_image(str(without_metadata), image, bit_depth=16)

    assert with_metadata.stat().st_size > without_metadata.stat().st_size
    decoded = imagecodecs.jpegxl_decode(with_metadata.read_bytes())
    np.testing.assert_array_equal(decoded, imagecodecs.jpegxl_decode(without_metadata.read_bytes()))
    np.testing.assert_array_equal(decoded, np.round(image * 65535))


def test_jpeg_xl_without_any_metadata_to_record_is_a_plain_image(tmp_path):
    output = tmp_path / 'output.jxl'

    warnings = save_image_with_metadata(str(output), _IMAGE, OutputMetadata())

    assert warnings == []
    assert _exif(_read(output), 'Exif.Image.Software') == image_metadata.software_name()
    assert imagecodecs.jpegxl_decode(output.read_bytes()).shape == (4, 6, 3)


@pytest.mark.parametrize('orientation', [2, 3, 4, 5, 6, 7, 8])
def test_jpeg_xl_turns_the_pixels_instead_of_keeping_an_orientation_flag(tmp_path, orientation):
    # Viewers ignore the Exif orientation of a JPEG XL file.
    source = tmp_path / 'source.jpg'
    _write_source_jpeg(source)
    flagged = exiv2.ImageFactory.open(str(source))
    flagged.readMetadata()
    flagged.exifData()['Exif.Image.Orientation'] = orientation
    flagged.xmpData()['Xmp.tiff.Orientation'] = str(orientation)
    flagged.writeMetadata()
    del flagged
    image = _gradient_image()
    output = tmp_path / 'output.jxl'

    save_image_with_metadata(str(output), image, OutputMetadata(source_path=str(source)), bit_depth=16)

    upright = apply_orientation(image, orientation)
    np.testing.assert_array_equal(imagecodecs.jpegxl_decode(output.read_bytes()), np.round(upright * 65535))
    saved = _read(output)
    assert _exif(saved, 'Exif.Image.Orientation') == '1'
    assert _xmp(saved)['Xmp.tiff.Orientation'] == '1'
    assert _exif(saved, 'Exif.Photo.PixelXDimension') == str(upright.shape[1])
    assert _exif(saved, 'Exif.Photo.PixelYDimension') == str(upright.shape[0])


def test_jpeg_xl_keeps_pixels_that_were_already_turned_upright(tmp_path):
    source = tmp_path / 'source.jpg'
    _write_source_jpeg(source)
    image = _gradient_image()
    output = tmp_path / 'output.jxl'

    save_image_with_metadata(
        str(output),
        image,
        OutputMetadata(source_path=str(source), source_is_oriented=True),
        bit_depth=16,
    )

    np.testing.assert_array_equal(imagecodecs.jpegxl_decode(output.read_bytes()), np.round(image * 65535))
    assert _exif(_read(output), 'Exif.Image.Orientation') == '1'


@pytest.mark.parametrize(
    ('color_space', 'expected_warnings'),
    [
        ('sRGB', []),
        ('Display P3', []),
        ('ProPhoto RGB', ['JPEG XL files cannot name the ProPhoto RGB colour space: tagged as sRGB']),
    ],
)
def test_jpeg_xl_warns_about_colour_spaces_it_cannot_name(tmp_path, color_space, expected_warnings):
    warnings = save_image_with_metadata(
        str(tmp_path / 'output.jxl'),
        _IMAGE,
        OutputMetadata(color_space=color_space, process=_PROCESS),
    )

    assert warnings == expected_warnings


@pytest.mark.parametrize(
    ('extension', 'bit_depth', 'expected_type'),
    [
        ('png', 16, 'uint16'),
        ('tif', 16, 'uint16'),
        ('tif', 32, 'float'),
        ('exr', 16, 'half'),
        ('jpeg', 16, 'uint8'),
    ],
)
def test_bit_depth_is_applied_and_survives_writing_the_metadata(tmp_path, extension, bit_depth, expected_type):
    source = tmp_path / 'source.jpg'
    _write_source_jpeg(source)
    image = _gradient_image()
    output = tmp_path / f'output.{extension}'

    save_image_with_metadata(
        str(output),
        image,
        OutputMetadata(source_path=str(source), process=_PROCESS),
        bit_depth=bit_depth,
    )

    image_input = oiio.ImageInput.open(str(output))
    try:
        spec = image_input.spec()
        pixels = image_input.read_image(spec.format)
    finally:
        image_input.close()
    assert str(spec.format) == expected_type
    assert (spec.width, spec.height) == (6, 4)
    if extension != 'jpeg':
        scale = 65535 if expected_type == 'uint16' else 1
        np.testing.assert_allclose(pixels / scale, image, atol=1e-3)


def test_quality_is_passed_to_the_image_writer(tmp_path):
    image = _gradient_image(32, 48)
    sizes = {}
    for quality in (30, 95):
        output = tmp_path / f'quality_{quality}.jpeg'
        save_image_with_metadata(str(output), image, OutputMetadata(), quality=quality)
        sizes[quality] = output.stat().st_size

    assert sizes[30] < sizes[95]


def test_colour_encoding_is_passed_to_the_image_writer(tmp_path):
    captured = {}

    def fake_save_image(filename, image_data, **options) -> None:
        captured.update(options)
        save_image(filename, image_data)

    save_image_with_metadata(
        str(tmp_path / 'output.jxl'),
        _IMAGE,
        OutputMetadata(color_space='Display P3', cctf_encoded=False),
        save_image=fake_save_image,
        bit_depth=16,
        quality=90,
    )

    assert captured == {'bit_depth': 16, 'quality': 90, 'color_space': 'Display P3', 'cctf_encoded': False}


@pytest.mark.parametrize('extension', ['jpeg', 'png', 'tif', 'exr', 'jxl'])
def test_unreadable_source_still_saves_the_image_and_reports_a_warning(tmp_path, extension):
    source = tmp_path / 'not_an_image.dng'
    source.write_bytes(b'this is not an image')
    output = tmp_path / f'output.{extension}'

    warnings = save_image_with_metadata(
        str(output),
        _IMAGE,
        OutputMetadata(source_path=str(source), process=_PROCESS),
    )

    assert len(warnings) == 1
    assert 'not_an_image.dng' in warnings[0]
    if extension == 'exr':
        assert _exr_attributes(output)['spektrafilm:FilmStock'] == 'kodak_gold_200'
    else:
        assert _xmp(_read(output))['Xmp.spektrafilm.FilmStock'] == 'kodak_gold_200'


@pytest.mark.parametrize('extension', ['jpeg', 'tif', 'exr', 'jxl'])
def test_missing_exiv2_still_saves_the_image_and_reports_a_warning(monkeypatch, tmp_path, extension):
    monkeypatch.setattr(image_metadata, '_load_exiv2', lambda: None)
    output = tmp_path / f'output.{extension}'

    warnings = save_image_with_metadata(str(output), _IMAGE, OutputMetadata(process=_PROCESS))

    assert len(warnings) == 1
    assert 'exiv2' in warnings[0]
    assert output.stat().st_size > 0


def test_errors_writing_the_image_itself_are_raised(tmp_path):
    with pytest.raises(ValueError, match='Unsupported file extension'):
        save_image_with_metadata(str(tmp_path / 'output.bmp'), _IMAGE, OutputMetadata(process=_PROCESS))
