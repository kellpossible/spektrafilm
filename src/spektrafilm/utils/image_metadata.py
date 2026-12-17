"""Carry image metadata from a source file into a saved output image.

Saved simulations keep the Exif, IPTC and XMP metadata of the photo they were
made from (camera, lens, exposure, capture time, GPS, captions, ...) and gain a
short record of the film process that was simulated.

Metadata is read with ``exiv2``, which understands most raw formats, and
written with it for JPEG and PNG. EXR cannot be written by ``exiv2``, so the
same metadata is converted to OpenImageIO attributes and stored in the EXR
header instead.

The copy is not verbatim. Tags that describe how the *source* pixels were
stored no longer apply to a rendered image and are dropped or corrected:
image structure, raw colour calibration (the DNG tags), embedded thumbnails,
raw development settings, the orientation flag once pixels have been rotated,
and the pixel dimensions and colour space.

A metadata problem never prevents the image from being saved; it is reported
as a warning instead.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from types import ModuleType

import numpy as np

from spektrafilm.utils.io import save_image_oiio

XMP_NAMESPACE_URI = 'https://github.com/andreavolpato/spektrafilm/ns/1.0/'
XMP_NAMESPACE_PREFIX = 'spektrafilm'

_SRGB = 'sRGB'
_ADOBE_RGB = 'Adobe RGB (1998)'
_EXIF_COLOR_SPACE_SRGB = 1
_EXIF_COLOR_SPACE_UNCALIBRATED = 65535

# Exif groups holding other images of the source file (raw data, previews).
_DROPPED_EXIF_GROUP_PREFIXES = ('SubImage', 'Image2', 'Image3', 'Thumbnail', 'SubThumb')

# Main-image tags describing how the source pixels are stored.
_DROPPED_IMAGE_TAGS = frozenset({
    254, 255, 256, 257, 258, 259, 262, 263, 264, 265, 266,  # subfile type, size, sample layout
    273, 277, 278, 279, 284, 317, 320, 322, 323, 324, 325,  # strips, tiles, predictor, colour map
    330, 338, 339, 513, 514, 529, 530, 531, 532,  # sub-IFDs, sample format, JPEG and YCbCr layout
    700, 33421, 33422, 33723, 34377, 34675,  # XMP/IPTC/Photoshop/ICC blocks, CFA pattern
})
# DNG tags describe the raw sensor data and its colour calibration. The few
# that identify the camera, lens or original file are worth keeping.
_DNG_TAGS = range(50706, 53000)
_KEPT_DNG_TAGS = frozenset({50708, 50709, 50735, 50736, 50827})

_DROPPED_XMP_KEYS = frozenset({
    'Xmp.tiff.ImageWidth',
    'Xmp.tiff.ImageLength',
    'Xmp.tiff.BitsPerSample',
    'Xmp.tiff.Compression',
    'Xmp.tiff.PhotometricInterpretation',
    'Xmp.tiff.SamplesPerPixel',
    'Xmp.tiff.PlanarConfiguration',
    'Xmp.exif.PixelXDimension',
    'Xmp.exif.PixelYDimension',
    'Xmp.exif.ColorSpace',
    'Xmp.dc.format',
    'Xmp.photoshop.ICCProfile',
    'Xmp.photoshop.ColorMode',
})
# Raw development settings, and directories of gain maps or other media that
# were appended to the source file and are not part of the saved image.
_DROPPED_XMP_PREFIXES = (
    'Xmp.crs.',
    'Xmp.hdrgm.',
    'Xmp.HDRGainMap.',
    'Xmp.GContainer.',
    'Xmp.Container.',
    'Xmp.GCamera.',
    'Xmp.apdi.',
)

# Attributes OpenImageIO reports for the JPEG container used to convert
# metadata for EXR, rather than for the metadata itself.
_BRIDGE_CONTAINER_ATTRIBUTES = frozenset({
    'oiio:ColorSpace',
    'XResolution',
    'YResolution',
    'ResolutionUnit',
    'PixelAspectRatio',
    'ICCProfile',
    'Compression',
})
# Integer types the EXR header cannot store; OpenImageIO silently drops them.
_NARROW_INTEGER_TYPES = frozenset({'uint8', 'int8', 'uint16', 'int16'})


@dataclass(frozen=True, slots=True)
class FilmProcess:
    """The film process a saved image simulates."""

    film_stock: str
    print_paper: str | None
    """``None`` when the film was scanned directly instead of printed."""

    def describe(self) -> str:
        if self.print_paper is None:
            return f'{self.film_stock} film, scanned directly'
        return f'{self.film_stock} film printed on {self.print_paper} paper'


@dataclass(frozen=True, slots=True)
class OutputMetadata:
    """What to record in a saved image."""

    source_path: str | None = None
    """File whose metadata is carried over, usually the raw or input image."""
    source_is_oriented: bool = False
    """``True`` when loading the source already rotated its pixels upright, as
    the raw importer does. The orientation flag is then reset."""
    color_space: str = _SRGB
    cctf_encoded: bool = True
    process: FilmProcess | None = None


def software_name() -> str:
    try:
        return f'spektrafilm {importlib_metadata.version("spektrafilm")}'
    except importlib_metadata.PackageNotFoundError:
        return 'spektrafilm'


def _load_exiv2() -> ModuleType | None:
    try:
        import exiv2
    except ImportError:
        return None
    return exiv2


def _error_text(exc: Exception) -> str:
    return str(getattr(exc, 'message', None) or exc)


def _erase_exif_keys(exiv2: ModuleType, exif, keys: list[str]) -> None:
    for key in keys:
        exif_key = exiv2.ExifKey(key)
        while (position := exif.findKey(exif_key)) != exif.end():
            exif.erase(position)


def _erase_xmp_keys(exiv2: ModuleType, xmp, keys: list[str]) -> None:
    for key in keys:
        xmp_key = exiv2.XmpKey(key)
        while (position := xmp.findKey(xmp_key)) != xmp.end():
            xmp.erase(position)


def _is_source_specific_exif(datum) -> bool:
    group = datum.groupName()
    if group.startswith(_DROPPED_EXIF_GROUP_PREFIXES):
        return True
    if group != 'Image':
        return False
    tag = datum.tag()
    return tag in _DROPPED_IMAGE_TAGS or (tag in _DNG_TAGS and tag not in _KEPT_DNG_TAGS)


def _is_source_specific_xmp(key: str) -> bool:
    # Array items and structure fields carry a suffix, e.g. ``Xmp.crs.ToneCurve[1]``.
    base_key = key.split('[', 1)[0].split('/', 1)[0]
    return base_key in _DROPPED_XMP_KEYS or key.startswith(_DROPPED_XMP_PREFIXES)


def _has_user_comment(exiv2: ModuleType, exif) -> bool:
    position = exif.findKey(exiv2.ExifKey('Exif.Photo.UserComment'))
    if position == exif.end():
        return False
    text = position.toString()
    if text.startswith('charset='):
        text = text.partition(' ')[2]
    return bool(text.strip(' \x00'))


def _fill_metadata(exiv2: ModuleType, image, metadata: OutputMetadata, width: int, height: int) -> list[str]:
    """Populate an exiv2 image with the metadata to save. Returns warnings."""
    warnings: list[str] = []

    if metadata.source_path:
        try:
            source = exiv2.ImageFactory.open(str(metadata.source_path))
            source.readMetadata()
        except (exiv2.Exiv2Error, OSError) as exc:
            source_name = Path(metadata.source_path).name
            warnings.append(f'metadata of {source_name} could not be read: {_error_text(exc)}')
        else:
            image.setExifData(source.exifData())
            image.setIptcData(source.iptcData())
            image.setXmpData(source.xmpData())

    exif = image.exifData()
    xmp = image.xmpData()

    exiv2.ExifThumb(exif).erase()
    _erase_exif_keys(exiv2, exif, [datum.key() for datum in exif if _is_source_specific_exif(datum)])
    _erase_xmp_keys(exiv2, xmp, [datum.key() for datum in xmp if _is_source_specific_xmp(datum.key())])

    software = software_name()
    exif['Exif.Image.Software'] = software
    exif['Exif.Photo.PixelXDimension'] = width
    exif['Exif.Photo.PixelYDimension'] = height

    if metadata.source_is_oriented:
        exif['Exif.Image.Orientation'] = 1
        if xmp.findKey(exiv2.XmpKey('Xmp.tiff.Orientation')) != xmp.end():
            xmp['Xmp.tiff.Orientation'] = '1'

    is_srgb = metadata.color_space == _SRGB and metadata.cctf_encoded
    exif['Exif.Photo.ColorSpace'] = _EXIF_COLOR_SPACE_SRGB if is_srgb else _EXIF_COLOR_SPACE_UNCALIBRATED
    if not is_srgb:
        # The interoperability index names the colour space too (R98 is sRGB).
        _erase_exif_keys(exiv2, exif, ['Exif.Iop.InteroperabilityIndex'])
        if metadata.color_space == _ADOBE_RGB and metadata.cctf_encoded:
            exif['Exif.Iop.InteroperabilityIndex'] = 'R03'

    if metadata.process is not None:
        exiv2.XmpProperties.registerNs(XMP_NAMESPACE_URI, XMP_NAMESPACE_PREFIX)
        xmp[f'Xmp.{XMP_NAMESPACE_PREFIX}.Version'] = software.partition(' ')[2] or 'unknown'
        xmp[f'Xmp.{XMP_NAMESPACE_PREFIX}.FilmStock'] = metadata.process.film_stock
        _erase_xmp_keys(exiv2, xmp, [f'Xmp.{XMP_NAMESPACE_PREFIX}.PrintPaper'])
        if metadata.process.print_paper is not None:
            xmp[f'Xmp.{XMP_NAMESPACE_PREFIX}.PrintPaper'] = metadata.process.print_paper
        # Keep a comment the photographer wrote; only fill an empty one.
        if not _has_user_comment(exiv2, exif):
            exif['Exif.Photo.UserComment'] = f'charset=Ascii Simulated with {software}: {metadata.process.describe()}'

    return warnings


def _embed_metadata(filename: str, metadata: OutputMetadata, width: int, height: int) -> list[str]:
    """Write metadata into an already saved JPEG or PNG. Returns warnings."""
    exiv2 = _load_exiv2()
    if exiv2 is None:
        return ['metadata not written: the exiv2 package is not available']

    try:
        image = exiv2.ImageFactory.open(str(filename))
        image.readMetadata()
        warnings = _fill_metadata(exiv2, image, metadata, width, height)
        image.writeMetadata()
    except (exiv2.Exiv2Error, OSError) as exc:
        return [f'metadata not written: {_error_text(exc)}']
    return warnings


def _process_attributes(process: FilmProcess | None) -> list[tuple[str, str, object]]:
    software = software_name()
    attributes: list[tuple[str, str, object]] = [('Software', 'string', software)]
    if process is not None:
        attributes.append((f'{XMP_NAMESPACE_PREFIX}:Version', 'string', software.partition(' ')[2] or 'unknown'))
        attributes.append((f'{XMP_NAMESPACE_PREFIX}:FilmStock', 'string', process.film_stock))
        if process.print_paper is not None:
            attributes.append((f'{XMP_NAMESPACE_PREFIX}:PrintPaper', 'string', process.print_paper))
    return attributes


def _header_attributes(metadata: OutputMetadata, width: int, height: int) -> tuple[list[tuple[str, object, object]], list[str]]:
    """Convert the metadata to OpenImageIO attributes, for formats exiv2 cannot write.

    The metadata is written to a temporary JPEG with exiv2 and read back with
    OpenImageIO, which translates Exif, GPS and IPTC fields to its attribute
    names. Returns ``(attributes, warnings)``.
    """
    import OpenImageIO as oiio

    process_attributes = _process_attributes(metadata.process)
    exiv2 = _load_exiv2()
    if exiv2 is None:
        return process_attributes, ['source metadata not written: the exiv2 package is not available']

    attributes: list[tuple[str, object, object]] = []
    try:
        with tempfile.TemporaryDirectory() as directory:
            bridge_path = str(Path(directory) / 'metadata.jpg')
            bridge = exiv2.ImageFactory.create(exiv2.ImageType.jpeg, bridge_path)
            warnings = _fill_metadata(exiv2, bridge, metadata, width, height)
            bridge.writeMetadata()
            del bridge

            bridge_input = oiio.ImageInput.open(bridge_path)
            if bridge_input is None:
                raise OSError(oiio.geterror())
            try:
                for attribute in bridge_input.spec().extra_attribs:
                    if attribute.name in _BRIDGE_CONTAINER_ATTRIBUTES or attribute.name.startswith('jpeg:'):
                        continue
                    if str(attribute.type) in _NARROW_INTEGER_TYPES:
                        attributes.append((attribute.name, 'int', int(attribute.value)))
                    else:
                        attributes.append((attribute.name, attribute.type, attribute.value))
            finally:
                bridge_input.close()
    except (exiv2.Exiv2Error, OSError) as exc:
        return process_attributes, [f'source metadata not written: {_error_text(exc)}']

    replaced = {name for name, _type, _value in process_attributes}
    attributes = [attribute for attribute in attributes if attribute[0] not in replaced]
    return attributes + process_attributes, warnings


def save_image_with_metadata(
    filename: str,
    image_data: np.ndarray,
    metadata: OutputMetadata,
    *,
    save_image: Callable[..., None] = save_image_oiio,
) -> list[str]:
    """Save an image and record ``metadata`` in it.

    Parameters
    ----------
    filename
        Output path. The extension selects the format, as in ``save_image_oiio``.
    image_data
        RGB image with shape ``(height, width, 3)``.
    metadata
        The source file to carry metadata over from and the process to record.
    save_image
        Function that writes the pixels, ``save_image_oiio`` by default.

    Returns
    -------
    list[str]
        Warnings about metadata that could not be carried over. Errors writing
        the image itself are raised by ``save_image``.
    """
    height, width = image_data.shape[:2]

    if Path(filename).suffix.lower() == '.exr':
        attributes, warnings = _header_attributes(metadata, width, height)
        save_image(filename, image_data, attributes=attributes)
        return warnings

    save_image(filename, image_data)
    return _embed_metadata(filename, metadata, width, height)


__all__ = [
    'FilmProcess',
    'OutputMetadata',
    'save_image_with_metadata',
    'software_name',
]
