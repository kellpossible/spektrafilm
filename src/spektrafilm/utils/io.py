import numpy as np
import scipy.interpolate
import json
import OpenImageIO as oiio
import importlib.resources as pkg_resources
from dataclasses import dataclass


################################################################################
# 16-bit PNG I/O
################################################################################

def load_image_oiio(filename):
    # Open the image file
    in_img = oiio.ImageInput.open(filename)
    if not in_img:
        raise IOError("Could not open image file: " + filename)
    
    try:
        spec = in_img.spec()
        
        # Determine the native pixel format:
        # Use "uint16" for PNG and "half" for EXR if applicable.
        if spec.format == oiio.TypeDesc("uint8"): # for compatibility
            read_type = oiio.TypeDesc("uint8")
        elif spec.format == oiio.TypeDesc("uint16"):
            read_type = oiio.TypeDesc("uint16")
        elif spec.format == oiio.TypeDesc("half"):
            read_type = oiio.TypeDesc("half")
        elif spec.format == oiio.TypeDesc("float"):
            read_type = oiio.TypeDesc("float")
        else:
            # Fallback: use "uint16" by default. You might choose "float" if desired.
            read_type = oiio.TypeDesc("uint16")
        
        # Read the image data using the chosen type
        pixels = in_img.read_image(read_type)
        if pixels is None:
            raise Exception("Failed to read image data from " + filename)
        
        # Convert the raw data to a NumPy array and reshape it
        np_pixels = np.array(pixels)
        np_pixels = np_pixels.reshape(spec.height, spec.width, spec.nchannels)
        
        if spec.format == oiio.TypeDesc("uint16"):
            np_pixels = np.double(np_pixels)/(2**16-1)
        if spec.format == oiio.TypeDesc("uint8"):
            np_pixels = np.double(np_pixels)/(2**8-1)
        
        return np_pixels
    finally:
        in_img.close()

@dataclass(frozen=True, slots=True)
class OutputFormat:
    """An image file format the simulation output can be saved in."""

    name: str
    extensions: tuple[str, ...]
    """File extensions, the preferred one first."""
    bit_depths: tuple[int, ...]
    """Bits per channel the format can store, in increasing order. 8 and 16 are
    integers, 32 is floating point; OpenEXR stores 16 bits as half floats."""
    default_bit_depth: int
    has_quality: bool = False
    """``True`` for formats with lossy compression controlled by a quality."""


OUTPUT_FORMATS = (
    OutputFormat('JPEG', ('jpeg', 'jpg'), (8,), 8, has_quality=True),
    OutputFormat('PNG', ('png',), (8, 16), 8),
    OutputFormat('TIFF', ('tif', 'tiff'), (8, 16, 32), 8),
    OutputFormat('OpenEXR', ('exr',), (16, 32), 32),
    OutputFormat('JPEG XL', ('jxl',), (8, 16, 32), 8, has_quality=True),
)
_OUTPUT_FORMAT_BY_EXTENSION = {
    extension: output_format for output_format in OUTPUT_FORMATS for extension in output_format.extensions
}
_JPEG = _OUTPUT_FORMAT_BY_EXTENSION['jpeg']
_OPENEXR = _OUTPUT_FORMAT_BY_EXTENSION['exr']
_JPEG_XL = _OUTPUT_FORMAT_BY_EXTENSION['jxl']

# Colour encodings a JPEG XL file can declare without an ICC profile, as
# (primaries, white point, transfer function of the encoded values).
_JPEG_XL_COLOR_ENCODINGS = {
    'sRGB': ('SRGB', 'D65', 'SRGB'),
    'Display P3': ('P3', 'D65', 'SRGB'),
    'DCI-P3': ('P3', 'DCI', 'DCI'),
    'ITU-R BT.2020': ('BT2100', 'D65', 'BT709'),
}


def output_format(filename):
    """Return the ``OutputFormat`` selected by the extension of ``filename``."""
    extension = str(filename).rsplit('.', 1)[-1].lower()
    try:
        return _OUTPUT_FORMAT_BY_EXTENSION[extension]
    except KeyError:
        raise ValueError("Unsupported file extension: " + extension) from None


def output_bit_depth(filename, bit_depth=None):
    """Return the bit depth a file is written with when ``bit_depth`` is asked for.

    Formats that cannot store the requested depth use the smallest one that
    holds it, or their largest. ``None`` selects the default of the format.
    """
    file_format = output_format(filename)
    if bit_depth is None:
        return file_format.default_bit_depth
    return next((depth for depth in file_format.bit_depths if depth >= bit_depth), file_format.bit_depths[-1])


def describe_output(filename, bit_depth=None, quality=None):
    """Describe how a file is written, e.g. ``'16 bit PNG'`` or ``'8 bit JPEG, quality 90'``."""
    file_format = output_format(filename)
    depth = output_bit_depth(filename, bit_depth)
    is_float = depth == 32 or file_format is _OPENEXR
    description = f"{depth} bit {'float ' if is_float else ''}{file_format.name}"
    if file_format is _JPEG_XL and _is_lossless(quality):
        return description + ', lossless'
    if file_format.has_quality and quality is not None:
        return description + f', quality {_checked_quality(quality)}'
    return description


def jpeg_xl_color_encoding_is_exact(color_space):
    """Whether a JPEG XL file can declare ``color_space`` (otherwise it is tagged as sRGB)."""
    return color_space in _JPEG_XL_COLOR_ENCODINGS


def apply_orientation(image, orientation):
    """Rotate or mirror an image according to its Exif/TIFF ``Orientation`` tag."""
    if orientation in (5, 6, 7, 8):
        image = image.swapaxes(0, 1)
    if orientation in (2, 3, 6, 7):
        image = image[:, ::-1]
    if orientation in (3, 4, 7, 8):
        image = image[::-1]
    return np.ascontiguousarray(image)


def _checked_quality(quality):
    quality = int(quality)
    if not 1 <= quality <= 100:
        raise ValueError(f"Quality must be between 1 and 100, got {quality}")
    return quality


def _is_lossless(quality):
    return quality is None or _checked_quality(quality) == 100


def _to_samples(image_data, bit_depth):
    """Convert a float image to the sample type of ``bit_depth``.

    Integer depths clip to [0, 1] and round to the nearest level, with
    undefined (NaN) pixels written as black. 32 bit keeps the float values.
    """
    if bit_depth == 32:
        return image_data.astype(np.float32)
    sample_type = np.uint8 if bit_depth == 8 else np.uint16
    levels = np.iinfo(sample_type).max
    scaled = np.clip(np.nan_to_num(image_data, nan=0.0), 0, 1) * levels
    return np.round(scaled).astype(sample_type)


def save_image(filename, image_data, bit_depth=None, quality=None, attributes=None,
               color_space='sRGB', cctf_encoded=True):
    """
    Save a floating-point image with 3 channels, in the format selected by the
    file extension: JPEG, PNG, TIFF, OpenEXR or JPEG XL (see ``OUTPUT_FORMATS``).

    Parameters:
      filename (str): The output file name (e.g., "saved_image.png" or "saved_image.jxl")
      image_data (np.ndarray): The input image data as a NumPy array with shape (height, width, 3).
      bit_depth (int): Bits per channel, 8, 16 or 32 (float). Formats that cannot store
        it use the nearest depth they can, see ``output_bit_depth``. ``None`` selects the
        default of the format: 8 bit, or 32 bit float for OpenEXR.
      quality (int): Compression quality from 1 to 100 for JPEG and JPEG XL. JPEG XL is
        lossless at 100. ``None`` selects the default of the format: 98 for JPEG and
        lossless for JPEG XL.
      attributes (iterable): Optional metadata for the file header, see ``save_image_oiio``.
        Not stored in JPEG XL files.
      color_space (str), cctf_encoded (bool): Colour space of ``image_data`` and whether it
        is encoded with its transfer function. Only JPEG XL records them in the image.
    """
    if output_format(filename) is _JPEG_XL:
        save_image_jxl(filename, image_data, bit_depth=bit_depth, quality=quality,
                       color_space=color_space, cctf_encoded=cctf_encoded)
    else:
        save_image_oiio(filename, image_data, bit_depth=bit_depth, attributes=attributes, quality=quality)


def save_image_oiio(filename, image_data, bit_depth=None, attributes=None, quality=None):
    """
    Save a floating-point (double) image with 3 channels with OpenImageIO.
    For PNG and TIFF files, the image data is scaled to [0,255] and saved as uint8, or
    to [0,65535] and saved as uint16 when bit_depth is 16. TIFF also stores 32-bit floats.
    For JPEG files, the image data is scaled to the [0,255] range and saved as uint8.
    For EXR files, the image data is saved as 32-bit floats, or as 16-bit half floats
    when bit_depth is 8 or 16.

    Parameters:
      filename (str): The output file name (e.g., "saved_image.png", "saved_image.jpg", or "saved_image.exr")
      image_data (np.ndarray): The input image data as a NumPy array with shape (height, width, 3).
      bit_depth (int): Bits per channel, see ``save_image``.
      attributes (iterable): Optional metadata to store in the file header, as
        (name, type, value) tuples where type is an OpenImageIO TypeDesc or its name.
      quality (int): JPEG compression quality from 1 to 100, 98 when not given.
    """
    # Extract image dimensions and number of channels
    height, width, nchannels = image_data.shape

    # Determine file type based on extension
    file_format = output_format(filename)
    if file_format is _JPEG_XL:
        raise ValueError("OpenImageIO cannot write JPEG XL files, use save_image")
    depth = output_bit_depth(filename, bit_depth)

    # Create an ImageSpec with the proper data type
    if file_format is _OPENEXR and depth == 16:
        # numpy's float16 is OpenImageIO's "half".
        sample_type = "half"
        data_to_write = image_data.astype(np.float16)
    else:
        sample_type = {8: "uint8", 16: "uint16", 32: "float"}[depth]
        data_to_write = _to_samples(image_data, depth)
    spec = oiio.ImageSpec(width, height, nchannels, oiio.TypeDesc(sample_type))
    if file_format is _JPEG and quality is not None:
        spec.attribute("Compression", f"jpeg:{_checked_quality(quality)}")

    for name, attribute_type, value in attributes or ():
        if isinstance(attribute_type, str):
            attribute_type = oiio.TypeDesc(attribute_type)
        spec.attribute(name, attribute_type, value)

    # Create an ImageOutput for writing the file
    out = oiio.ImageOutput.create(filename)
    if not out:
        raise IOError("Could not create output image: " + filename)
    
    try:
        out.open(filename, spec)
        # Write the image data; write_image accepts the NumPy array directly.
        out.write_image(data_to_write)
    finally:
        out.close()


def save_image_jxl(filename, image_data, bit_depth=None, quality=None, color_space='sRGB', cctf_encoded=True):
    """
    Save a floating-point image with 3 channels as a JPEG XL file.

    The file declares the colour encoding of the image. JPEG XL can only name a
    few colour spaces without an ICC profile (see ``jpeg_xl_color_encoding_is_exact``);
    other colour spaces are declared with sRGB primaries.

    Parameters:
      filename (str): The output file name.
      image_data (np.ndarray): The input image data as a NumPy array with shape (height, width, 3).
      bit_depth (int): 8 or 16 for integers, 32 for floats. 8 when not given.
      quality (int): Compression quality from 1 to 100. 100, or not given, is lossless.
      color_space (str): Name of the RGB colour space of ``image_data``.
      cctf_encoded (bool): Whether ``image_data`` is encoded with the transfer function
        of the colour space, rather than linear.
    """
    import imagecodecs

    primaries, white_point, transfer = _JPEG_XL_COLOR_ENCODINGS.get(color_space, _JPEG_XL_COLOR_ENCODINGS['sRGB'])
    try:
        encoded = imagecodecs.jpegxl_encode(
            _to_samples(image_data, output_bit_depth(filename, bit_depth)),
            level=None if _is_lossless(quality) else _checked_quality(quality),
            lossless=_is_lossless(quality),
            primaries=primaries,
            whitepoint=white_point,
            transfer=transfer if cctf_encoded else 'LINEAR',
            # The container lets metadata boxes be stored next to the image.
            usecontainer=True,
            numthreads=0,
        )
    except imagecodecs.JpegxlError as exc:
        raise IOError(f"Could not encode JPEG XL image: {exc}") from exc
    with open(filename, 'wb') as file:
        file.write(encoded)

################################################################################
# Neutral filter values
################################################################################

NEUTRAL_PRINT_FILTERS_FILENAME = 'neutral_print_filters.json'


def save_neutral_print_filters(neutral_print_filters):
    package = pkg_resources.files('spektrafilm.data.filters')
    resource = package / NEUTRAL_PRINT_FILTERS_FILENAME
    with resource.open("w") as file:
        json.dump(neutral_print_filters, file, indent=4)


def read_neutral_print_filters():
    package = pkg_resources.files('spektrafilm.data.filters')
    resource = package / NEUTRAL_PRINT_FILTERS_FILENAME
    with resource.open("r") as file:
        return json.load(file)

################################################################################
# Profiles
################################################################################

def load_dichroic_filters(wavelengths, brand='thorlabs'):
    channels = ['c','m','y']
    filters = np.zeros((np.size(wavelengths), 3))
    for i, channel in enumerate(channels):
        package = pkg_resources.files('spektrafilm.data.filters.dichroics')
        filename = brand+'/filter_'+channel+'.csv'
        resource = package / filename
        with resource.open("r") as file:
            data = np.loadtxt(file, delimiter=',')
            unique_index = np.unique(data[:,0], return_index=True)[1]
            data = data[unique_index,:]
            # filters[:,i] = scipy.interpolate.CubicSpline(data[:,0], data[:,1]/100)(wavelengths)
            filters[:,i] = scipy.interpolate.Akima1DInterpolator(data[:,0], data[:,1]/100)(wavelengths)
    return filters

def load_filter(wavelengths, name='KG3', brand='schott', filter_type='heat_absorbing', percent_transmittance=False):
    transmittance = np.zeros_like(wavelengths)
    package = pkg_resources.files('spektrafilm.data.filters.'+filter_type)
    filename = brand+'/'+name+'.csv'
    resource = package / filename
    if percent_transmittance: scale = 100
    else: scale = 1
    with resource.open("r") as file:
        data = np.loadtxt(file, delimiter=',')
        unique_index = np.unique(data[:,0], return_index=True)[1]
        data = data[unique_index,:]
        # transmittance = scipy.interpolate.CubicSpline(data[:,0], data[:,1]/scale)(wavelengths)
        transmittance = scipy.interpolate.Akima1DInterpolator(data[:,0], data[:,1]/scale)(wavelengths)
    return transmittance
