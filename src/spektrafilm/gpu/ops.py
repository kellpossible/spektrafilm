"""Image operations running as Metal compute kernels.

Each function mirrors a piece of the CPU pipeline and documents which one, so
the CPU implementation can serve as the reference in tests. All operations
take and return :class:`~spektrafilm.gpu.metal.GpuImage` objects, never modify
their inputs, and only queue work: results are computed when the context is
flushed or an image is copied back with ``to_numpy``.

The parameter structs packed here must match the ones declared in the
``shaders/*.metal`` sources field for field.
"""

from __future__ import annotations

import struct

import numpy as np

from spektrafilm.gpu.metal import GpuImage, MetalContext
from spektrafilm.utils.fast_interp_lut import prepare_lut_pchip_3d

_IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
_SIGMA_EPSILON = 1e-15  # scipy.ndimage.gaussian_filter skips axes below this


def _triple(value) -> tuple[float, float, float]:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        return (float(array),) * 3
    flat = array.reshape(-1)
    if flat.size != 3:
        raise ValueError(f'expected a scalar or three values, got shape {array.shape}')
    return (float(flat[0]), float(flat[1]), float(flat[2]))


def _matrix(value) -> tuple[float, ...]:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3, 3):
        raise ValueError(f'expected a 3x3 matrix, got shape {array.shape}')
    return tuple(float(item) for item in array.reshape(-1))


def _dims(image: GpuImage) -> tuple[int, int]:
    return image.width, image.height


def _same_size(first: GpuImage, second: GpuImage) -> None:
    if first.shape != second.shape:
        raise ValueError(f'image sizes differ: {first.shape} and {second.shape}')


################################################################################
# Pointwise arithmetic


def affine_combine(ctx: MetalContext, x: GpuImage, y: GpuImage | None = None, *,
                   a=1.0, b=0.0, c=1.0, d=0.0) -> GpuImage:
    """``(a * x + b * y) * c + d`` with per-channel coefficients."""
    if y is None:
        y, b = x, 0.0
    _same_size(x, y)
    out = ctx.empty(x.height, x.width)
    params = struct.pack('<2I12f', *_dims(x), *_triple(a), *_triple(b), *_triple(c), *_triple(d))
    ctx.run('affine_combine', *_dims(x), params, (x, y, out))
    return out


def multiply(ctx: MetalContext, x: GpuImage, y: GpuImage) -> GpuImage:
    _same_size(x, y)
    out = ctx.empty(x.height, x.width)
    params = struct.pack('<2I12f', *_dims(x), *([0.0] * 12))
    ctx.run('multiply', *_dims(x), params, (x, y, out))
    return out


def scaled_log10(ctx: MetalContext, x: GpuImage, scale=1.0, *, exp10_input: bool = False) -> GpuImage:
    """``log10(max(v * scale, 0) + 1e-10)`` with ``v = 10**x`` if ``exp10_input`` else ``x``."""
    out = ctx.empty(x.height, x.width)
    params = struct.pack('<2I3fI', *_dims(x), *_triple(scale), int(exp10_input))
    ctx.run('scaled_log10', *_dims(x), params, (x, out))
    return out


def scaled_exp10(ctx: MetalContext, x: GpuImage, scale=1.0) -> GpuImage:
    """``10**x * scale``."""
    out = ctx.empty(x.height, x.width)
    params = struct.pack('<2I3fI', *_dims(x), *_triple(scale), 0)
    ctx.run('scaled_exp10', *_dims(x), params, (x, out))
    return out


def matrix_transform(ctx: MetalContext, x: GpuImage, first, second=None, *,
                     scale=1.0, clip_between: bool = False) -> GpuImage:
    """``second @ f(first @ x) * scale`` with ``f = max(., 0)`` when ``clip_between``."""
    out = ctx.empty(x.height, x.width)
    second_values = _IDENTITY if second is None else _matrix(second)
    params = struct.pack('<2I9f9f3fI', *_dims(x), *_matrix(first), *second_values,
                         *_triple(scale), int(clip_between))
    ctx.run('matrix_transform', *_dims(x), params, (x, out))
    return out


################################################################################
# Curves


def _inverse_steps(axis: np.ndarray) -> np.ndarray:
    # Steps of the axis as the kernel sees it, rounded to single precision, so
    # the interpolation weight stays within [0, 1] even between knots that are
    # closer together than single precision can resolve.
    steps = np.diff(axis.astype(np.float32).astype(np.float64), axis=0)
    with np.errstate(divide='ignore'):
        return np.where(steps != 0, 1.0 / np.where(steps != 0, steps, 1.0), 0.0)


def interp_curves(ctx: MetalContext, x: GpuImage, axis, values, *,
                  subtract: GpuImage | None = None) -> GpuImage:
    """Per-channel linear interpolation, as ``spektrafilm.utils.fast_interp.fast_interp``.

    ``axis`` is ``(K,)`` or ``(K, 3)`` and ``values`` is ``(K, 3)``. With
    ``subtract`` the lookup position is ``x - subtract``.
    """
    axis = np.asarray(axis, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if axis.ndim == 1:
        axis = np.repeat(axis[:, None], 3, axis=1)
    if axis.shape != values.shape or axis.shape[1] != 3:
        raise ValueError(f'axis {axis.shape} and values {values.shape} must both be (K, 3)')
    if subtract is not None:
        _same_size(x, subtract)
    out = ctx.empty(x.height, x.width)
    params = struct.pack('<4I', *_dims(x), axis.shape[0], int(subtract is not None))
    ctx.run('interp_curves', *_dims(x), params, (
        x,
        subtract if subtract is not None else x,
        ctx.table(axis),
        ctx.table(values),
        ctx.table(_inverse_steps(axis)),
        out,
    ))
    return out


def couplers_correction(ctx: MetalContext, density: GpuImage, couplers_matrix, density_max, *,
                        high_exposure_shift: float = 0.0, positive: bool = False) -> GpuImage:
    """Log exposure correction of DIR couplers before diffusion.

    Mirrors the first half of
    ``spektrafilm.model.couplers.compute_exposure_correction_dir_couplers``.
    """
    out = ctx.empty(density.height, density.width)
    params = struct.pack('<2I9f3ffI', *_dims(density), *_matrix(couplers_matrix),
                         *_triple(density_max), float(high_exposure_shift), int(positive))
    ctx.run('couplers_correction', *_dims(density), params, (density, out))
    return out


################################################################################
# Spatial filters


def gaussian_kernel_half(sigma: float, truncate: float) -> np.ndarray:
    """Centre and one side of the kernel used by ``scipy.ndimage.gaussian_filter``."""
    sigma = float(sigma)
    radius = int(truncate * sigma + 0.5)
    offsets = np.arange(radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 / (sigma * sigma) * offsets ** 2)
    return weights / (weights[0] + 2.0 * np.sum(weights[1:]))


def gaussian_blur(ctx: MetalContext, image: GpuImage, sigma, *, truncate: float = 4.0) -> GpuImage:
    """Gaussian blur of the two image axes with one sigma (in pixels) per channel.

    Equivalent to ``scipy.ndimage.gaussian_filter(channel, sigma, truncate=truncate)``
    with the default ``reflect`` boundary, applied to each channel. Channels
    with a zero sigma are passed through.
    """
    sigmas = _triple(sigma)
    kernels = [
        gaussian_kernel_half(value, truncate) if value > _SIGMA_EPSILON else np.ones(1)
        for value in sigmas
    ]
    radius = max(kernel.size for kernel in kernels) - 1
    if radius == 0:
        return image
    weights = np.zeros((radius + 1, 3), dtype=np.float64)
    for channel, kernel in enumerate(kernels):
        weights[:kernel.size, channel] = kernel
    weights_buffer = ctx.table(weights)

    result = image
    for vertical in (1, 0):  # scipy filters axis 0 (rows) first
        out = ctx.empty(image.height, image.width)
        params = struct.pack('<4I', *_dims(image), radius, vertical)
        ctx.run('gaussian_blur_pass', *_dims(image), params, (result, weights_buffer, out))
        result = out
    return result


# Sizes up to which the positions of the output samples fit the 32-bit integers of the kernel.
_UPSCALE_MAX_POSITION = 2 ** 31 - 1
# Below this size a line is shorter than the reach of the cubic spline.
UPSCALE_MIN_SIZE = 4


def rescaled_shape(height: int, width: int, scale: float) -> tuple[int, int]:
    """Output size of ``skimage.transform.rescale`` for an image of this size."""
    output = np.maximum(np.round(scale * np.array([height, width], dtype=np.float64)), 1)
    return int(output[0]), int(output[1])


def can_upscale_cubic(height: int, width: int, output_height: int, output_width: int) -> bool:
    """Whether ``upscale_cubic`` supports these sizes."""
    return all(
        size >= UPSCALE_MIN_SIZE and output_size >= size and (2 * output_size + 1) * size <= _UPSCALE_MAX_POSITION
        for size, output_size in ((height, output_height), (width, output_width))
    )


def spline_coefficients(ctx: MetalContext, image: GpuImage) -> GpuImage:
    """Cubic spline coefficients of the two image axes.

    Equivalent to ``scipy.ndimage.spline_filter1d(order=3, mode='mirror')``
    along the rows and then the columns.
    """
    coefficients = ctx.empty(image.height, image.width)
    ctx.run('spline_prefilter_pass', 1, image.height, struct.pack('<3I', *_dims(image), 0), (image, coefficients))
    # the second pass works in place on the result of the first
    ctx.run('spline_prefilter_pass', image.width, 1, struct.pack('<3I', *_dims(image), 1), (coefficients, coefficients))
    return coefficients


def upscale_cubic(ctx: MetalContext, image: GpuImage, output_height: int, output_width: int, *,
                  clip_range: tuple[float, float]) -> GpuImage:
    """Cubic spline upscaling to ``output_height`` x ``output_width``.

    Equivalent to ``skimage.transform.rescale(image, scale, channel_axis=2, order=3)``
    for ``scale >= 1``, with the output size from ``rescaled_shape``: a zoom
    with ``scipy.ndimage.zoom(order=3, mode='mirror', grid_mode=True)`` of
    each channel, clipped to ``clip_range``, which skimage takes as the lowest
    and highest value of the whole input.
    """
    if not can_upscale_cubic(image.height, image.width, output_height, output_width):
        raise ValueError(f'cannot upscale {image.height}x{image.width} to {output_height}x{output_width}')
    coefficients = spline_coefficients(ctx, image)
    out = ctx.empty(output_height, output_width)
    params = struct.pack('<4I2f', output_width, output_height, image.width, image.height,
                         float(clip_range[0]), float(clip_range[1]))
    ctx.run('spline_zoom', output_width, output_height, params, (coefficients, out))
    return out


def nearest_indices(size: int, output_size: int) -> np.ndarray:
    """Source index of each output sample of ``scipy.ndimage.zoom(order=0, grid_mode=True)``."""
    position = np.arange(output_size, dtype=np.float64)
    position += 0.5
    position *= size / output_size
    position -= 0.5
    return np.clip(np.floor(position + 0.5).astype(np.intp), 0, size - 1)


def downscale_antialiased(ctx: MetalContext, image: GpuImage, scale: float, *, truncate: float = 4.0) -> GpuImage:
    """Anti-aliased nearest-neighbour downscale.

    Equivalent to ``skimage.transform.rescale(image, scale, channel_axis=2, order=0)``
    for ``scale < 1``: a Gaussian filter with sigma ``(factor - 1) / 2`` per
    axis and mirrored borders, sampled at the nearest source pixels. Only the
    sampled pixels are filtered.
    """
    output_height = int(max(np.round(scale * image.height), 1))
    output_width = int(max(np.round(scale * image.width), 1))
    half_kernels = []
    for size, output_size in ((image.height, output_height), (image.width, output_width)):
        sigma = max(0.0, (size / output_size - 1.0) / 2.0)
        half_kernels.append(gaussian_kernel_half(sigma, truncate) if sigma > _SIGMA_EPSILON else np.ones(1))
    weights_y, weights_x = half_kernels
    out = ctx.empty(output_height, output_width)
    params = struct.pack('<6I', output_width, output_height, image.width, image.height,
                         weights_x.size - 1, weights_y.size - 1)
    ctx.run('gaussian_sample', output_width, output_height, params, (
        image,
        ctx.table(nearest_indices(image.height, output_height), dtype=np.uint32),
        ctx.table(nearest_indices(image.width, output_width), dtype=np.uint32),
        ctx.table(weights_y),
        ctx.table(weights_x),
        out,
    ))
    return out


################################################################################
# Lookup tables and spectral integration


def rgb_to_raw_hanatos(ctx: MetalContext, rgb: GpuImage, rgb_to_xyz, tc_lut, *, scale: float = 1.0) -> GpuImage:
    """RGB to film raw exposure through the hanatos2025 chromaticity LUT.

    Mirrors ``_rgb_to_tc_b`` followed by ``apply_lut_cubic_2d`` and the
    brightness scaling in ``spektrafilm.utils.spectral_upsampling``.
    ``rgb_to_xyz`` maps linear input RGB to XYZ adapted to the film reference
    illuminant, ``tc_lut`` is the ``(L, L, 3)`` LUT of raw exposures.
    """
    tc_lut = np.asarray(tc_lut)
    if tc_lut.ndim != 3 or tc_lut.shape[0] != tc_lut.shape[1] or tc_lut.shape[2] != 3 or tc_lut.shape[0] < 2:
        raise ValueError(f'expected an (L, L, 3) LUT with L >= 2, got shape {tc_lut.shape}')
    out = ctx.empty(rgb.height, rgb.width)
    params = struct.pack('<2I9ffI', *_dims(rgb), *_matrix(rgb_to_xyz), float(scale), tc_lut.shape[0])
    ctx.run('rgb_to_raw_hanatos', *_dims(rgb), params, (rgb, ctx.table(tc_lut), out))
    return out


def apply_lut_3d(ctx: MetalContext, image: GpuImage, lut, data_min, data_max) -> GpuImage:
    """Monotone cubic 3D LUT lookup over the range ``[data_min, data_max]``.

    Mirrors ``spektrafilm.utils.lut.compute_with_lut`` with a precomputed LUT
    (PCHIP interpolation of ``spektrafilm.utils.fast_interp_lut``).
    """
    data_min = np.asarray(_triple(data_min))
    data_max = np.asarray(_triple(data_max))
    if np.any(data_max <= data_min):
        raise ValueError('xmax must be greater than xmin')
    lut, slope_x, slope_y, slope_z, cell_min, cell_max = prepare_lut_pchip_3d(np.asarray(lut))
    out = ctx.empty(image.height, image.width)
    params = struct.pack('<3I3f3f', *_dims(image), lut.shape[0],
                         *data_min, *(1.0 / (data_max - data_min)))
    ctx.run('lut3d_pchip', *_dims(image), params, (
        image,
        ctx.table(lut),
        ctx.table(slope_x),
        ctx.table(slope_y),
        ctx.table(slope_z),
        ctx.table(cell_min),
        ctx.table(cell_max),
        out,
    ))
    return out


def spectral_transmission(ctx: MetalContext, cmy: GpuImage, channel_density, base_density,
                          weights, *, scale=1.0, offset=0.0) -> GpuImage:
    """Integrate light transmitted by a CMY dye stack against three spectral weights.

    Computes ``log10(max(sum_l 10**-(base_l + cmy . dye_l) * weights_l * scale + offset, 0) + 1e-10)``,
    the per-pixel work of ``compute_density_spectral`` + ``density_to_light``
    + the spectral contraction in the printing and scanning stages.
    ``weights`` already includes the illuminant. Wavelengths where any input
    is NaN contribute nothing, as on the CPU.
    """
    channel_density = np.array(channel_density, dtype=np.float64)
    weights = np.array(weights, dtype=np.float64)
    count = channel_density.shape[0]
    base = np.zeros(count) if base_density is None else np.array(base_density, dtype=np.float64)
    if channel_density.shape != (count, 3) or weights.shape != (count, 3) or base.shape != (count,):
        raise ValueError('spectral tables must share their wavelength axis')
    invalid = np.isnan(channel_density).any(axis=1) | np.isnan(base) | np.isnan(weights).any(axis=1)
    channel_density[invalid] = 0.0
    base[invalid] = 0.0
    weights[invalid] = 0.0
    out = ctx.empty(cmy.height, cmy.width)
    params = struct.pack('<3I3f3f', *_dims(cmy), count, *_triple(scale), *_triple(offset))
    ctx.run('spectral_transmission', *_dims(cmy), params, (
        cmy,
        ctx.table(channel_density),
        ctx.table(base),
        ctx.table(weights),
        out,
    ))
    return out


################################################################################
# Scanner output


def scan_xyz_to_rgb(ctx: MetalContext, log_xyz: GpuImage, xyz_to_rgb, *,
                    correction: tuple[float, float] | None = None,
                    glare: GpuImage | None = None, glare_xyz=(0.0, 0.0, 0.0)) -> GpuImage:
    """``10**log_xyz`` to linear RGB, with black/white correction and glare.

    ``correction`` is the ``(slope, offset)`` of the luminance mapping of
    ``ColorReferenceService.black_white_xyz_correction``. ``glare`` carries the
    glare amount in its first channel and is added as ``glare * glare_xyz``.
    """
    if glare is not None:
        _same_size(log_xyz, glare)
    slope, offset = correction if correction is not None else (1.0, 0.0)
    out = ctx.empty(log_xyz.height, log_xyz.width)
    params = struct.pack('<2I9f3f2f2I', *_dims(log_xyz), *_matrix(xyz_to_rgb), *_triple(glare_xyz),
                         float(slope), float(offset), int(correction is not None), int(glare is not None))
    ctx.run('scan_xyz_to_rgb', *_dims(log_xyz), params, (
        log_xyz,
        glare if glare is not None else log_xyz,
        out,
    ))
    return out


TRANSFER_LINEAR = 0
TRANSFER_SRGB = 1


def encode_output(ctx: MetalContext, rgb: GpuImage, *, matrix=None,
                  transfer: int = TRANSFER_LINEAR, clip: bool = True) -> GpuImage:
    """Optional 3x3 matrix, transfer function and clip to ``[0, 1]``."""
    out = ctx.empty(rgb.height, rgb.width)
    matrix_values = _IDENTITY if matrix is None else _matrix(matrix)
    params = struct.pack('<2I9f2I', *_dims(rgb), *matrix_values, int(transfer), int(clip))
    ctx.run('encode_output', *_dims(rgb), params, (rgb, out))
    return out


################################################################################
# Stochastic effects


def new_seed() -> int:
    """Seed for the GPU random streams, drawn from numpy's global generator.

    Seeding numpy (``np.random.seed``) therefore makes GPU grain and glare
    reproducible.
    """
    return int(np.random.randint(0, 2 ** 32, dtype=np.uint64))


def lognormal_parameters(mean: float, std: float) -> tuple[float, float]:
    """``(mu, sigma)`` of the underlying normal, as ``fast_lognormal_from_mean_std``."""
    if mean <= 0:
        return 0.0, 0.0
    sigma_squared = np.log(1.0 + (std * std) / (mean * mean))
    return float(np.log(mean) - sigma_squared / 2.0), float(np.sqrt(sigma_squared))


def lognormal_noise(ctx: MetalContext, height: int, width: int, mean, std, *,
                    channels: int = 3, seed: int, stream: int = 0) -> GpuImage:
    """Independent lognormal noise with the given linear-space mean and std.

    Statistically equivalent to ``fast_lognormal_from_mean_std``; channels
    beyond ``channels`` are zero.
    """
    parameters = [lognormal_parameters(m, s) for m, s in zip(_triple(mean), _triple(std))]
    out = ctx.empty(height, width)
    params = struct.pack('<2I3f3f3I', width, height,
                         *(mu for mu, _ in parameters), *(sigma for _, sigma in parameters),
                         int(channels), seed & 0xFFFFFFFF, int(stream))
    ctx.run('lognormal_noise', width, height, params, (out,))
    return out


def grain_sublayers(ctx: MetalContext, density: GpuImage, channel: int, axis, layer_curves, *,
                    density_min, density_max, particles, uniformity: float, seed: int,
                    sign: float = 1.0) -> GpuImage:
    """Particle grain of the three sub-layers of one colour channel.

    The channel density, multiplied by ``sign``, is split over the sub-layers
    by interpolating ``layer_curves`` (``(K, 3)``) along ``axis`` (``(K,)``), as
    ``interp_density_cmy_layers`` does, then each sub-layer goes through the
    particle model of ``layer_particle_model``. The result holds one
    sub-layer per channel, before the dye cloud blur.
    """
    axis = np.asarray(axis, dtype=np.float64)
    layer_curves = np.asarray(layer_curves, dtype=np.float64)
    if axis.ndim != 1 or layer_curves.shape != (axis.size, 3):
        raise ValueError('axis must be (K,) and layer_curves (K, 3)')
    out = ctx.empty(density.height, density.width)
    params = struct.pack('<4If3f3f3ffI', *_dims(density), axis.size, int(channel), float(sign),
                         *_triple(density_min), *_triple(density_max), *_triple(particles),
                         float(uniformity), seed & 0xFFFFFFFF)
    ctx.run('grain_sublayers', *_dims(density), params, (
        density,
        ctx.table(axis),
        ctx.table(layer_curves),
        ctx.table(_inverse_steps(axis)),
        out,
    ))
    return out


def sum_into_channel(ctx: MetalContext, source: GpuImage, target: GpuImage, channel: int, *,
                     scale: float = 1.0, offset: float = 0.0) -> None:
    """``target[channel] = sum(source channels) * scale + offset``, in place."""
    _same_size(source, target)
    params = struct.pack('<3I2f', *_dims(source), int(channel), float(scale), float(offset))
    ctx.run('sum_into_channel', *_dims(source), params, (source, target))


def grain_simple(ctx: MetalContext, density: GpuImage, *, density_min, density_max, particles,
                 uniformity, sub_layers: int, seed: int) -> GpuImage:
    """Single-layer particle grain, as ``apply_grain_to_density`` before its blur."""
    out = ctx.empty(density.height, density.width)
    params = struct.pack('<2I3f3f3f3f2I', *_dims(density), *_triple(density_min), *_triple(density_max),
                         *_triple(particles), *_triple(uniformity), max(int(sub_layers), 1),
                         seed & 0xFFFFFFFF)
    ctx.run('grain_simple', *_dims(density), params, (density, out))
    return out
