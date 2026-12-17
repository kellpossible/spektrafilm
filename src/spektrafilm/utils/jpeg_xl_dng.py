"""Fallback decoder for JPEG XL compressed DNG files.

DNG 1.7 allows image data to be stored as JPEG XL (TIFF compression 52546).
iPhone ProRAW captures use it when the camera's ProRAW format is set to one of
the "JPEG XL" options. The LibRaw build bundled with ``rawpy`` cannot decode
these files, so the image is decoded here with ``tifffile`` and ``imagecodecs``
and converted to linear ACES2065-1 RGB.

The colour handling deliberately mirrors what LibRaw does for DNG files, so a
JPEG XL DNG renders the same as any other raw file loaded through ``rawpy``:

- the daylight (D65) ``ColorMatrix`` is used, scaled by ``AnalogBalance`` and
  ``CameraCalibration``;
- white balance is a per-channel scale in camera space, taken either from
  ``AsShotNeutral`` or from the camera's response to D65 white, with channels
  clipped at the white level afterwards;
- balanced camera RGB is mapped so that camera white lands on the white of the
  output colourspace.

Only demosaiced (``LinearRaw``) three-channel images are supported, which is
what ProRAW and lossy JPEG XL DNGs contain. ``ForwardMatrix`` tags, opcode
lists and the ``ProfileGainTableMap`` tone map are ignored, as LibRaw does.
"""

from __future__ import annotations

from collections.abc import Sequence
from os import PathLike
from typing import TYPE_CHECKING

import colour
import numpy as np

if TYPE_CHECKING:
    from tifffile import TiffPage

_COMPRESSION_JPEG_XL = 52546
_PHOTOMETRIC_LINEAR_RAW = 34892

_TAG_ORIENTATION = 274
_TAG_LINEARIZATION_TABLE = 50712
_TAG_BLACK_LEVEL = 50714
_TAG_WHITE_LEVEL = 50717
_TAG_COLOR_MATRICES = (50721, 50722)
_TAG_CAMERA_CALIBRATIONS = (50723, 50724)
_TAG_ANALOG_BALANCE = 50727
_TAG_AS_SHOT_NEUTRAL = 50728
_TAG_CALIBRATION_ILLUMINANTS = (50778, 50779)

_TIFF_RATIONAL_TYPES = (5, 10)
_ILLUMINANT_D65 = 21

_SRGB_COLOURSPACE = colour.RGB_COLOURSPACES['sRGB']
_ACES_COLOURSPACE = colour.RGB_COLOURSPACES['ACES2065-1']


def _tag_values(ifds: Sequence[TiffPage], code: int) -> np.ndarray | None:
    """Return a numeric tag as a flat float array from the first IFD that has it."""
    for ifd in ifds:
        tag = ifd.tags.get(code)
        if tag is None:
            continue
        values = np.atleast_1d(np.asarray(tag.value, dtype=np.float64))
        if int(tag.dtype) in _TIFF_RATIONAL_TYPES:
            # tifffile returns rationals as flat (numerator, denominator) pairs.
            values = values.reshape(-1, 2)
            values = values[:, 0] / values[:, 1]
        return values
    return None


def _find_raw_ifd(main_ifd: TiffPage) -> TiffPage:
    """Return the full-resolution JPEG XL image of a DNG.

    The primary image (``NewSubfileType`` 0) is usually stored in a SubIFD, next
    to a reduced-resolution preview in the main IFD.
    """
    candidates = [main_ifd, *(main_ifd.pages or ())]
    primary = [
        ifd for ifd in candidates
        if int(ifd.compression) == _COMPRESSION_JPEG_XL and int(ifd.subfiletype) == 0
    ]
    if not primary:
        raise ValueError('This DNG does not contain a JPEG XL compressed primary image.')

    raw_ifd = primary[0]
    if int(raw_ifd.photometric) != _PHOTOMETRIC_LINEAR_RAW or raw_ifd.samplesperpixel != 3:
        raise ValueError(
            'This DNG stores sensor mosaic (Bayer) data with JPEG XL compression. '
            'Only demosaiced JPEG XL DNGs, such as iPhone ProRAW, can be loaded. '
            'Re-export the file as a DNG without JPEG XL compression, for example '
            'with Adobe DNG Converter.'
        )
    return raw_ifd


def _linearise(
    stored: np.ndarray,
    linearization_table: np.ndarray | None,
    black_level: np.ndarray | None,
    white_level: np.ndarray | None,
) -> np.ndarray:
    """Map stored sample values to linear camera RGB in ``[0, 1]``."""
    channels = stored.shape[-1]

    if linearization_table is not None:
        table = linearization_table.astype(np.float32)
        # Values past the end of the table map to its last entry.
        linear = table[np.minimum(stored, len(table) - 1)]
        default_white = float(table.max())
    else:
        linear = stored.astype(np.float32)
        default_white = float(np.iinfo(stored.dtype).max)

    def per_channel(values: np.ndarray | None, default: float, name: str) -> np.ndarray:
        if values is None:
            return np.full(channels, default, dtype=np.float32)
        if values.size not in (1, channels):
            raise ValueError(f'Unsupported {name} layout in this DNG ({values.size} values).')
        return np.broadcast_to(values.astype(np.float32), (channels,))

    black = per_channel(black_level, 0.0, 'BlackLevel')
    white = per_channel(white_level, default_white, 'WhiteLevel')

    linear -= black
    linear /= white - black
    return np.clip(linear, 0.0, 1.0, out=linear)


def _xyz_to_camera_matrix(ifds: Sequence[TiffPage]) -> np.ndarray:
    """Build the XYZ to camera RGB matrix from the DNG colour tags.

    When two calibrations are present the D65 one is used, falling back to the
    second, which is the cooler illuminant by convention.
    """
    illuminants = [_tag_values(ifds, code) for code in _TAG_CALIBRATION_ILLUMINANTS]
    available = [
        index for index, code in enumerate(_TAG_COLOR_MATRICES)
        if (matrix := _tag_values(ifds, code)) is not None and matrix.size == 9
    ]
    if not available:
        raise ValueError('This DNG has no usable ColorMatrix tag, so its colours cannot be interpreted.')

    selected = available[-1]
    for index in available:
        if illuminants[index] is not None and int(illuminants[index][0]) == _ILLUMINANT_D65:
            selected = index
            break

    xyz_to_camera = _tag_values(ifds, _TAG_COLOR_MATRICES[selected]).reshape(3, 3)

    calibration = _tag_values(ifds, _TAG_CAMERA_CALIBRATIONS[selected])
    if calibration is not None and calibration.size == 9:
        xyz_to_camera = calibration.reshape(3, 3) @ xyz_to_camera

    analog_balance = _tag_values(ifds, _TAG_ANALOG_BALANCE)
    if analog_balance is not None and analog_balance.size == 3:
        xyz_to_camera = np.diag(analog_balance) @ xyz_to_camera

    return xyz_to_camera


def _camera_to_aces(
    camera: np.ndarray,
    xyz_to_camera: np.ndarray,
    as_shot_neutral: np.ndarray | None,
) -> np.ndarray:
    """Convert linear camera RGB to white-balanced linear ACES2065-1 RGB.

    ``as_shot_neutral`` is the camera RGB of a neutral under the scene
    illuminant. ``None`` balances for daylight (D65) instead.
    """
    srgb_to_camera = xyz_to_camera @ _SRGB_COLOURSPACE.matrix_RGB_to_XYZ
    daylight_neutral = srgb_to_camera.sum(axis=1)
    neutral = daylight_neutral if as_shot_neutral is None else as_shot_neutral

    # Scale so no channel is attenuated: a clipped highlight stays clipped in
    # every channel and therefore renders neutral.
    multipliers = neutral.max() / neutral
    balanced_camera_to_srgb = np.linalg.inv(srgb_to_camera / daylight_neutral[:, np.newaxis])
    srgb_to_aces = colour.matrix_RGB_to_RGB(
        _SRGB_COLOURSPACE,
        _ACES_COLOURSPACE,
        chromatic_adaptation_transform='Bradford',
    )
    balanced_camera_to_aces = srgb_to_aces @ balanced_camera_to_srgb

    balanced = camera * multipliers.astype(np.float32)
    np.clip(balanced, 0.0, 1.0, out=balanced)
    rgb = balanced @ balanced_camera_to_aces.T.astype(np.float32)
    return np.clip(rgb, 0.0, 1.0, out=rgb)


def _apply_orientation(image: np.ndarray, orientation: int) -> np.ndarray:
    """Rotate or mirror an image according to its TIFF ``Orientation`` tag."""
    if orientation in (5, 6, 7, 8):
        image = image.swapaxes(0, 1)
    if orientation in (2, 3, 6, 7):
        image = image[:, ::-1]
    if orientation in (3, 4, 7, 8):
        image = image[::-1]
    return np.ascontiguousarray(image)


def load_jpeg_xl_dng(raw_path: str | PathLike[str], *, use_camera_wb: bool) -> np.ndarray:
    """Load a JPEG XL compressed DNG as linear ACES2065-1 RGB.

    Parameters
    ----------
    raw_path
        Path to the DNG file.
    use_camera_wb
        When ``True``, white balance with the as-shot neutral recorded by the
        camera. When ``False``, or when the file records no as-shot neutral,
        balance for daylight (D65), matching LibRaw's default output.

    Returns
    -------
    numpy.ndarray
        ``float32`` RGB image in ``[0, 1]``, rotated to its display orientation.

    Raises
    ------
    ValueError
        If the file is not a supported JPEG XL DNG or cannot be decoded.
    """
    import tifffile

    try:
        with tifffile.TiffFile(str(raw_path)) as tif:
            main_ifd = tif.pages[0]
            raw_ifd = _find_raw_ifd(main_ifd)
            ifds = (raw_ifd, main_ifd)

            stored = raw_ifd.asarray()
            linearization_table = _tag_values(ifds, _TAG_LINEARIZATION_TABLE)
            black_level = _tag_values(ifds, _TAG_BLACK_LEVEL)
            white_level = _tag_values(ifds, _TAG_WHITE_LEVEL)
            xyz_to_camera = _xyz_to_camera_matrix(ifds)
            as_shot_neutral = _tag_values(ifds, _TAG_AS_SHOT_NEUTRAL)
            orientation = _tag_values((main_ifd, raw_ifd), _TAG_ORIENTATION)
    except RuntimeError as exc:
        # imagecodecs reports codec failures as RuntimeError subclasses.
        raise ValueError(f'Could not decode the JPEG XL image data in this DNG: {exc}') from exc

    if not use_camera_wb or as_shot_neutral is None or as_shot_neutral.size != 3 or not np.all(as_shot_neutral > 0):
        as_shot_neutral = None

    camera = _linearise(stored, linearization_table, black_level, white_level)
    rgb = _camera_to_aces(camera, xyz_to_camera, as_shot_neutral)
    return _apply_orientation(rgb, 1 if orientation is None else int(orientation[0]))


__all__ = ['load_jpeg_xl_dng']
