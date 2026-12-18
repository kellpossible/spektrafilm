"""Each Metal kernel against the CPU function it mirrors."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import colour
import numpy as np
import pytest
import scipy.ndimage
from opt_einsum import contract
from skimage.transform import rescale

pytest.importorskip("hypothesis")  # property-based tests, installed with the dev extra

from hypothesis import given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from spektrafilm.config import STANDARD_OBSERVER_CMFS
from spektrafilm.gpu import ops
from spektrafilm.gpu.stages import _decode_input_cctf, _output_transfer
from spektrafilm.model.couplers import compute_exposure_correction_dir_couplers
from spektrafilm.model.emulsion import compute_density_spectral
from spektrafilm.model.illuminants import standard_illuminant
from spektrafilm.model.stocks import FilmStocks, PrintPapers
from spektrafilm.profiles.io import load_profile
from spektrafilm.runtime.services import ResizingService
from spektrafilm.utils.conversions import density_to_light
from spektrafilm.utils.fast_interp import fast_interp
from spektrafilm.utils.lut import compute_with_lut
from spektrafilm.utils.spectral_upsampling import (
    compute_hanatos2025_tc_lut,
    hanatos2025_midgray_normalization,
    hanatos2025_rgb_to_xyz_matrix,
    mallett2019_matrices,
    rgb_to_raw_hanatos2025,
    rgb_to_raw_mallett2019,
)

from .properties import property_settings  # noqa: E402

pytestmark = pytest.mark.unit

COLOR_SPACES = ("sRGB", "DCI-P3", "Display P3", "Adobe RGB (1998)", "ITU-R BT.2020", "ProPhoto RGB", "ACES2065-1")
FILM_STOCKS = tuple(stock.value for stock in FilmStocks)
PRINT_PAPERS = tuple(paper.value for paper in PrintPapers)

shapes = st.tuples(st.integers(1, 40), st.integers(1, 40))
seeds = st.integers(0, 2 ** 32 - 1)


def random_image(seed: int, shape: tuple[int, int], low: float = 0.0, high: float = 1.0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(low, high, size=(*shape, 3))


def run(metal, operation, *images, **kwargs) -> np.ndarray:
    """Run one op on numpy inputs and return the result as float64."""
    with metal.session():
        return operation(metal, *(metal.upload(image) for image in images), **kwargs).to_numpy()


def assert_close(actual: np.ndarray, expected: np.ndarray, *, rtol: float = 2e-5, atol: float = 2e-6) -> None:
    """Single precision agreement, relative to the magnitude of the reference image."""
    assert actual.shape == expected.shape
    scale = max(float(np.max(np.abs(expected))), 1.0) if expected.size else 1.0
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol * scale)


################################################################################
# Buffers


def test_upload_and_download_round_trip(metal) -> None:
    image = random_image(0, (7, 5), -3.0, 3.0)
    with metal.session():
        result = metal.upload(image).to_numpy()
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, image.astype(np.float32).astype(np.float64))


def test_upload_rejects_images_that_are_not_three_channel(metal) -> None:
    with metal.session(), pytest.raises(ValueError, match="H x W x 3"):
        metal.upload(np.zeros((4, 4)))


def test_operations_do_not_modify_their_inputs(metal) -> None:
    image = random_image(1, (9, 11))
    with metal.session():
        source = metal.upload(image)
        ops.gaussian_blur(metal, source, 2.0)
        ops.affine_combine(metal, source, a=3.0, d=1.0)
        ops.scaled_log10(metal, source)
        np.testing.assert_array_equal(source.to_numpy(), image.astype(np.float32).astype(np.float64))


def test_buffers_are_reused_within_a_session_and_released_after(metal) -> None:
    with metal.session():
        first = metal.upload(random_image(2, (6, 6)))
        first_buffer = first.buffer
        del first
        second = metal.empty(6, 6)
        assert second.buffer is first_buffer
        del second
    assert not metal._pool  # pylint: disable=protected-access


################################################################################
# Pointwise arithmetic


@property_settings(30)
@given(seed=seeds, shape=shapes, coefficients=st.lists(st.floats(-3, 3), min_size=12, max_size=12))
def test_affine_combine_matches_numpy(metal, seed, shape, coefficients) -> None:
    x = random_image(seed, shape, -2, 2)
    y = random_image(seed + 1, shape, -2, 2)
    a, b, c, d = (np.array(coefficients[i:i + 3]) for i in range(0, 12, 3))
    result = run(metal, ops.affine_combine, x, y, a=a, b=b, c=c, d=d)
    assert_close(result, (a * x + b * y) * c + d, atol=1e-5)


@property_settings(20)
@given(seed=seeds, shape=shapes)
def test_multiply_matches_numpy(metal, seed, shape) -> None:
    x = random_image(seed, shape, -2, 2)
    y = random_image(seed + 1, shape, -2, 2)
    assert_close(run(metal, ops.multiply, x, y), x * y)


@property_settings(30)
@given(seed=seeds, shape=shapes, scale=st.floats(1e-3, 1e3), exponent=st.integers(-12, 3))
def test_scaled_log10_matches_numpy_including_non_positive_values(metal, seed, shape, scale, exponent) -> None:
    x = random_image(seed, shape, -1, 1) * 10.0 ** exponent
    x[0, 0] = (0.0, -5.0, 1e-12)
    expected = np.log10(np.fmax(x * scale, 0.0) + 1e-10)
    assert_close(run(metal, ops.scaled_log10, x, scale=scale), expected, atol=1e-5)


@property_settings(30)
@given(seed=seeds, shape=shapes, scale=st.floats(1e-2, 1e2))
def test_exp10_kernels_match_numpy(metal, seed, shape, scale) -> None:
    x = random_image(seed, shape, -10, 3)
    assert_close(run(metal, ops.scaled_exp10, x, scale=scale), 10 ** x * scale, rtol=5e-5)
    expected = np.log10(np.fmax(10 ** x * scale, 0.0) + 1e-10)
    assert_close(run(metal, ops.scaled_log10, x, scale=scale, exp10_input=True), expected, atol=1e-5)


################################################################################
# Spatial filters


@property_settings(60)
@given(
    seed=seeds,
    shape=shapes,
    sigma=st.one_of(
        st.floats(0.05, 12.0),
        st.tuples(*[st.one_of(st.just(0.0), st.floats(0.05, 12.0))] * 3),
    ),
    truncate=st.sampled_from([2.0, 4.0, 7.0]),
)
def test_gaussian_blur_matches_scipy_for_any_size_and_sigma(metal, seed, shape, sigma, truncate) -> None:
    """Includes kernels far larger than the image, where the border reflects many times."""
    image = random_image(seed, shape, 0, 4)
    sigmas = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (3,))
    expected = np.stack(
        [scipy.ndimage.gaussian_filter(image[..., c], sigmas[c], truncate=truncate) for c in range(3)],
        axis=-1,
    )
    assert_close(run(metal, ops.gaussian_blur, image, sigma=sigma, truncate=truncate), expected)


def test_gaussian_blur_matches_scipy_multichannel_sigma_convention(metal) -> None:
    image = random_image(3, (33, 21))
    expected = scipy.ndimage.gaussian_filter(image, (2.5, 2.5, 0))
    assert_close(run(metal, ops.gaussian_blur, image, sigma=2.5), expected)


def test_gaussian_blur_with_zero_sigma_returns_the_input(metal) -> None:
    with metal.session():
        image = metal.upload(random_image(4, (5, 5)))
        assert ops.gaussian_blur(metal, image, 0.0) is image
        assert ops.gaussian_blur(metal, image, (0.0, 0.0, 0.0)) is image


@property_settings(40)
@given(seed=seeds, shape=st.tuples(st.integers(1, 700), st.integers(1, 700)))
def test_downscale_antialiased_matches_the_cpu_auto_exposure_preview(metal, seed, shape) -> None:
    longest = max(shape)
    if longest <= 256:
        shape = (shape[0] + 257, shape[1])
        longest = shape[0]
    image = random_image(seed, shape, 0, 2)
    expected = ResizingService(SimpleNamespace(), 35.0).small_preview(image)
    result = run(metal, ops.downscale_antialiased, image, scale=256 / longest)
    assert_close(result, expected)


################################################################################
# Upscaling


upscale_shapes = st.tuples(st.integers(4, 70), st.integers(4, 70))
upscale_factors = st.one_of(st.sampled_from([1.0, 1.5, 2.0, 3.0]), st.floats(1.0, 4.0))


def _upscale(metal, image: np.ndarray, factor: float) -> np.ndarray:
    return _upscale_clipped(metal, image, factor, (image.min(), image.max()))


def _upscale_clipped(metal, image: np.ndarray, factor: float, clip_range: tuple[float, float]) -> np.ndarray:
    output_height, output_width = ops.rescaled_shape(*image.shape[:2], factor)
    return run(
        metal,
        ops.upscale_cubic,
        image,
        output_height=output_height,
        output_width=output_width,
        clip_range=clip_range,
    )


@property_settings(60)
@given(seed=seeds, shape=st.tuples(st.integers(2, 90), st.integers(2, 90)))
def test_spline_coefficients_match_scipy_for_short_and_long_lines(metal, seed, shape) -> None:
    """Lines shorter than the reach of the filter are mirrored back and forth within it."""
    image = random_image(seed, shape, -1, 3)
    expected = scipy.ndimage.spline_filter1d(image, 3, axis=1, mode="mirror")
    expected = scipy.ndimage.spline_filter1d(expected, 3, axis=0, mode="mirror")
    assert_close(run(metal, ops.spline_coefficients, image), expected, rtol=5e-5, atol=5e-6)


def test_spline_coefficients_leave_the_input_untouched(metal) -> None:
    image = random_image(1, (9, 11))
    with metal.session():
        uploaded = metal.upload(image)
        ops.spline_coefficients(metal, uploaded).to_numpy()
        np.testing.assert_array_equal(uploaded.to_numpy(), image.astype(np.float32))


@property_settings(120)
@given(seed=seeds, shape=upscale_shapes, factor=upscale_factors, low=st.sampled_from([0.0, -2.0]), high=st.sampled_from([1.0, 40.0]))
def test_upscale_cubic_matches_skimage_rescale(metal, seed, shape, factor, low, high) -> None:
    image = random_image(seed, shape, low, high)
    expected = rescale(image, factor, channel_axis=2, order=3)
    assert_close(_upscale(metal, image, factor), expected, rtol=5e-5, atol=5e-6)


@pytest.mark.parametrize("factor", [1.0, 1.5, 2.0, 3.3])
def test_upscale_cubic_clips_the_overshoot_of_edges_like_skimage(metal, factor) -> None:
    # A spline rings around a step; skimage clips the result to the range of the input.
    image = np.zeros((12, 16, 3))
    image[:, 8:] = 1.0
    image[5:, :, 1] = 0.25
    expected = rescale(image, factor, channel_axis=2, order=3)
    result = _upscale(metal, image, factor)
    assert_close(result, expected, rtol=5e-5, atol=5e-6)
    assert result.min() >= 0.0 and result.max() <= 1.0
    if factor > 1.0:
        unclipped = _upscale_clipped(metal, image, factor, (-10.0, 10.0))
        assert unclipped.min() < -0.01 and unclipped.max() > 1.01


def test_upscale_cubic_matches_skimage_for_an_image_wider_than_the_filter_horizon(metal) -> None:
    image = random_image(5, (6, 700))
    assert_close(_upscale(metal, image, 1.5), rescale(image, 1.5, channel_axis=2, order=3), rtol=5e-5, atol=5e-6)
    assert_close(_upscale(metal, image.swapaxes(0, 1).copy(), 2.0), rescale(image.swapaxes(0, 1), 2.0, channel_axis=2, order=3), rtol=5e-5, atol=5e-6)


@property_settings(200)
@given(height=st.integers(1, 5000), width=st.integers(1, 5000), factor=st.one_of(st.floats(0.05, 5.0), st.sampled_from([0.5, 1.5, 2.5])))
def test_rescaled_shape_is_the_output_shape_of_skimage(height, width, factor) -> None:
    orig_shape = np.asarray((height, width, 3))
    # as skimage.transform.rescale computes it, without resizing an image
    expected = np.maximum(np.round(np.concatenate((np.atleast_1d(factor), [factor, 1])) * orig_shape), 1)
    assert ops.rescaled_shape(height, width, factor) == (int(expected[0]), int(expected[1]))


@pytest.mark.parametrize(("shape", "factor"), [((5, 5), 1.5), ((7, 9), 2.0), ((4, 4), 1.1), ((6, 3), 2.5)])
def test_rescaled_shape_matches_a_real_rescale_at_half_way_sizes(shape, factor) -> None:
    assert ops.rescaled_shape(*shape, factor) == rescale(np.zeros((*shape, 3)), factor, channel_axis=2, order=3).shape[:2]


@pytest.mark.parametrize(
    ("height", "width", "output_height", "output_width", "expected"),
    [
        (4, 4, 4, 4, True),
        (4, 4, 8, 6, True),
        (3, 40, 6, 80, False),  # a line shorter than the reach of the spline
        (40, 3, 80, 6, False),
        (40, 40, 20, 80, False),  # scaling down along one axis
        (40, 40, 80, 39, False),
        (20000, 20000, 40000, 40000, True),
        (30000, 30000, 60000, 60000, False),  # positions no longer fit 32-bit integers
    ],
)
def test_can_upscale_cubic(height, width, output_height, output_width, expected) -> None:
    assert ops.can_upscale_cubic(height, width, output_height, output_width) is expected


def test_upscale_cubic_refuses_sizes_it_does_not_support(metal) -> None:
    with metal.session():
        image = metal.upload(random_image(0, (8, 8)))
        with pytest.raises(ValueError, match="cannot upscale"):
            ops.upscale_cubic(metal, image, 4, 16, clip_range=(0.0, 1.0))


################################################################################
# Curves


def single(values: np.ndarray) -> np.ndarray:
    """Round to single precision, the values a kernel actually receives."""
    return np.asarray(values, dtype=np.float32).astype(np.float64)


@st.composite
def curve_tables(draw, min_step: float = 0.0):
    """A sorted axis, optionally with repeated values, and arbitrary curve values."""
    count = draw(st.integers(2, 300))
    rng = np.random.default_rng(draw(seeds))
    steps = rng.uniform(min_step, 0.1, size=(count, 3))
    if min_step == 0.0 and draw(st.booleans()):
        steps[rng.uniform(size=steps.shape) < 0.2] = 0.0  # flat stretches, as in clipped density curves
    axis = np.cumsum(steps, axis=0) + rng.uniform(-4, 0)
    if draw(st.booleans()):
        axis = np.ascontiguousarray(axis[:, 0])  # one axis shared by all channels
    values = rng.uniform(-1, 3, size=(count, 3))
    return axis, values


@property_settings(60)
@given(seed=seeds, shape=shapes, tables=curve_tables())
def test_interp_curves_matches_fast_interp(metal, seed, shape, tables) -> None:
    """Same lookup semantics as the CPU: end points, repeated knots, exact knot hits.

    Curves with repeated knots are discontinuous, so both sides are given the
    same single precision positions and knots.
    """
    axis, values = single(tables[0]), tables[1]
    low, high = float(np.min(axis)) - 0.5, float(np.max(axis)) + 0.5
    x = single(random_image(seed, shape, low, high))
    knots = axis.reshape(axis.shape[0], -1)
    x[0, 0] = (low - 10, knots[0, 0], high + 10)  # far outside, and exactly on the first knot
    x[-1, -1] = knots[np.random.default_rng(seed).integers(0, knots.shape[0]), 0]  # on an inner knot
    expected = fast_interp(np.ascontiguousarray(x), axis, values)
    result = run(metal, ops.interp_curves, x, axis=axis, values=values)
    np.testing.assert_allclose(result, expected, atol=2e-5)


@property_settings(40)
@given(seed=seeds, shape=shapes, tables=curve_tables(min_step=0.02))
def test_interp_curves_with_subtract_matches_fast_interp(metal, seed, shape, tables) -> None:
    axis, values = tables
    low, high = float(np.min(axis)) - 0.5, float(np.max(axis)) + 0.5
    x = random_image(seed, shape, low, high)
    offset = random_image(seed + 1, shape, -0.3, 0.3)
    with metal.session():
        result = ops.interp_curves(metal, metal.upload(x), axis, values, subtract=metal.upload(offset)).to_numpy()
    expected = fast_interp(np.ascontiguousarray(x - offset), axis, values)
    # positions carry single precision rounding, which the steepest segment amplifies
    steepest = np.max(np.abs(np.diff(values, axis=0)) / np.diff(axis.reshape(axis.shape[0], -1), axis=0))
    np.testing.assert_allclose(result, expected, atol=steepest * 2e-6 + 2e-5)


@pytest.mark.parametrize("stock", FILM_STOCKS + PRINT_PAPERS)
def test_interp_curves_matches_fast_interp_on_every_profile_density_curve(metal, stock) -> None:
    profile = load_profile(stock)
    log_exposure = np.asarray(profile.data.log_exposure)
    density_curves = np.asarray(profile.data.density_curves)
    for gamma in (0.7, 1.0, 1.6):
        axis = log_exposure[:, None] / np.full(3, gamma)[None, :]
        x = random_image(5, (64, 64), -4.5, 5.5)
        expected = fast_interp(np.ascontiguousarray(x), axis, density_curves)
        result = run(metal, ops.interp_curves, x, axis=axis, values=density_curves)
        np.testing.assert_allclose(result, expected, atol=2e-5)


@property_settings(30)
@given(seed=seeds, shape=shapes, shift=st.floats(0, 1), positive=st.booleans())
def test_couplers_correction_matches_cpu(metal, seed, shape, shift, positive) -> None:
    rng = np.random.default_rng(seed)
    density = rng.uniform(0, 3, size=(*shape, 3))
    matrix = rng.uniform(0, 0.6, size=(3, 3))
    density_max = rng.uniform(2, 3.5, size=3)
    corrected = compute_exposure_correction_dir_couplers(
        np.zeros_like(density), density, density_max, matrix, 0,
        high_exposure_couplers_shift=shift, positive=positive,
    )
    result = run(metal, ops.couplers_correction, density, couplers_matrix=matrix,
                 density_max=density_max, high_exposure_shift=shift, positive=positive)
    assert_close(result, -corrected, atol=1e-5)


################################################################################
# Lookup tables


@property_settings(40)
@given(seed=seeds, shape=shapes, size=st.integers(2, 33))
def test_apply_lut_3d_matches_cpu_pchip_interpolation(metal, seed, shape, size) -> None:
    rng = np.random.default_rng(seed)
    mixing = rng.uniform(0.1, 1.0, size=(3, 3))
    data_min = rng.uniform(-0.5, 0.0, size=3)
    data_max = data_min + rng.uniform(1.0, 4.0, size=3)

    def calculation(density):
        return np.log10(10 ** -(density @ mixing.T) + 1e-10)

    data = rng.uniform(-1.0, 4.5, size=(*shape, 3))  # also outside the LUT range
    expected, lut = compute_with_lut(data, calculation, xmin=data_min, xmax=data_max, steps=size)
    result = run(metal, ops.apply_lut_3d, data, lut=lut, data_min=data_min, data_max=data_max)
    assert_close(result, expected, atol=1e-5)


@pytest.mark.parametrize("size, seed", [(3, 28), (4, 12), (4, 16), (7, 6), (9, 6)])
def test_apply_lut_3d_handles_non_monotonic_tables_like_the_cpu(metal, size, seed) -> None:
    """Tables that are not monotone make the cubic interpolant overshoot, which the CPU
    limits to the range of the surrounding cell. These tables and points have samples
    where that limit changes the result by more than 0.01."""
    rng = np.random.default_rng(seed)
    lut = rng.uniform(-1, 1, size=(size, size, size, 3))
    data = rng.uniform(0, 1, size=(24, 24, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # both sides report the table as not monotone
        expected, _ = compute_with_lut(data, None, steps=size, lut=lut)
        result = run(metal, ops.apply_lut_3d, data, lut=lut, data_min=0.0, data_max=1.0)
    assert_close(result, expected, atol=1e-5)


def test_apply_lut_3d_warns_about_non_monotonic_tables_like_the_cpu(metal) -> None:
    lut = np.random.default_rng(6).uniform(-1, 1, size=(9, 9, 9, 3))
    with pytest.warns(RuntimeWarning, match="not monotone"):
        run(metal, ops.apply_lut_3d, np.zeros((2, 2, 3)), lut=lut, data_min=0.0, data_max=1.0)


def test_apply_lut_3d_rejects_an_empty_range(metal) -> None:
    with metal.session(), pytest.raises(ValueError, match="xmax must be greater than xmin"):
        ops.apply_lut_3d(metal, metal.upload(np.zeros((2, 2, 3))), np.zeros((3, 3, 3, 3)), 1.0, 1.0)


def _film_sensitivity(stock: str) -> np.ndarray:
    return np.nan_to_num(10 ** np.asarray(load_profile(stock).data.log_sensitivity))


@property_settings(40)
@given(
    seed=seeds,
    shape=st.tuples(st.integers(1, 40), st.integers(2, 40)),
    stock=st.sampled_from(FILM_STOCKS),
    color_space=st.sampled_from(COLOR_SPACES),
    exponent=st.integers(-4, 2),
)
def test_rgb_to_raw_hanatos_matches_cpu(metal, seed, shape, stock, color_space, exponent) -> None:
    profile = load_profile(stock)
    sensitivity = _film_sensitivity(stock)
    illuminant = profile.info.reference_illuminant
    rgb = random_image(seed, shape, 0, 1) * 10.0 ** exponent
    rgb[0, 0] = 0.0  # black has no chromaticity
    rgb[0, 1] = (1.0, 0.0, 0.0)  # a pure primary, on the gamut boundary
    tc_lut = compute_hanatos2025_tc_lut(sensitivity)
    expected = rgb_to_raw_hanatos2025(rgb, sensitivity, color_space, False, illuminant, tc_lut=tc_lut)
    result = run(
        metal, ops.rgb_to_raw_hanatos, rgb,
        rgb_to_xyz=hanatos2025_rgb_to_xyz_matrix(color_space, illuminant),
        tc_lut=tc_lut,
        scale=1.0 / hanatos2025_midgray_normalization(sensitivity, color_space, illuminant),
    )
    assert_close(result, expected, rtol=2e-4, atol=1e-5)


@property_settings(30)
@given(seed=seeds, shape=shapes, stock=st.sampled_from(FILM_STOCKS), color_space=st.sampled_from(COLOR_SPACES))
def test_matrix_transform_matches_cpu_mallett_upsampling(metal, seed, shape, stock, color_space) -> None:
    sensitivity = _film_sensitivity(stock)
    illuminant = load_profile(stock).info.reference_illuminant
    rgb = random_image(seed, shape, -0.1, 1.5)  # negative linear sRGB is clipped by the method
    expected = rgb_to_raw_mallett2019(rgb, sensitivity, color_space, False, illuminant)
    first, second = mallett2019_matrices(sensitivity, color_space, illuminant)
    result = run(metal, ops.matrix_transform, rgb, first=first, second=second, clip_between=True)
    assert_close(result, expected, atol=1e-5)


@pytest.mark.parametrize("color_space", COLOR_SPACES)
def test_input_decoding_matches_colour(color_space) -> None:
    rgb = random_image(7, (16, 16), 0, 1)
    expected = colour.RGB_to_RGB(rgb, color_space, color_space, apply_cctf_decoding=True, apply_cctf_encoding=False)
    unchanged = colour.RGB_to_RGB(rgb, color_space, color_space, apply_cctf_decoding=False, apply_cctf_encoding=False)
    decoded = _decode_input_cctf(rgb, color_space)
    # RGB_to_RGB also applies its (near identity) matrix; reproduce it to isolate the decoding
    matrix = np.linalg.lstsq(rgb.reshape(-1, 3), unchanged.reshape(-1, 3), rcond=None)[0]
    np.testing.assert_allclose(decoded @ matrix, expected, rtol=1e-9, atol=1e-12)


################################################################################
# Spectral integration


def _spectral_reference(cmy, channel_density, base_density, illuminant, weights, scale, offset):
    density_spectral = compute_density_spectral(channel_density, cmy, base_density=base_density)
    light = density_to_light(density_spectral, illuminant)
    raw = contract("ijk,kl->ijl", light, weights) * scale + offset
    return np.log10(np.fmax(raw, 0.0) + 1e-10)


@pytest.mark.parametrize("stock", FILM_STOCKS)
@pytest.mark.parametrize("paper", ("kodak_portra_endura", "kodak_2383"))
def test_spectral_transmission_matches_cpu_print_exposure(metal, stock, paper) -> None:
    """Film dyes under enlarger light on to the paper sensitivities, NaN gaps in the data included."""
    film = load_profile(stock)
    sensitivity = np.nan_to_num(10 ** np.asarray(load_profile(paper).data.log_sensitivity))
    illuminant = standard_illuminant("TH-KG3")
    rng = np.random.default_rng(8)
    cmy = rng.uniform(-0.2, 3.0, size=(32, 32, 3))
    scale, offset = 37.5, np.array([0.01, 0.0, 0.02])
    expected = _spectral_reference(
        cmy, film.data.channel_density, film.data.base_density, illuminant, sensitivity, scale, offset
    )
    result = run(
        metal, ops.spectral_transmission, cmy,
        channel_density=film.data.channel_density,
        base_density=film.data.base_density,
        weights=np.asarray(illuminant)[:, None] * sensitivity,
        scale=scale,
        offset=offset,
    )
    np.testing.assert_allclose(result, expected, atol=2e-5)


@pytest.mark.parametrize("stock", FILM_STOCKS + PRINT_PAPERS)
def test_spectral_transmission_matches_cpu_scan(metal, stock) -> None:
    profile = load_profile(stock)
    illuminant = standard_illuminant(profile.info.viewing_illuminant)
    cmfs = np.asarray(STANDARD_OBSERVER_CMFS[:])
    normalization = np.sum(illuminant * cmfs[:, 1])
    cmy = np.random.default_rng(9).uniform(-0.2, 3.0, size=(32, 32, 3))
    expected = _spectral_reference(
        cmy, profile.data.channel_density, profile.data.base_density, illuminant, cmfs, 1.0 / normalization, 0.0
    )
    result = run(
        metal, ops.spectral_transmission, cmy,
        channel_density=profile.data.channel_density,
        base_density=profile.data.base_density,
        weights=np.asarray(illuminant)[:, None] * cmfs,
        scale=1.0 / normalization,
    )
    np.testing.assert_allclose(result, expected, atol=2e-5)


################################################################################
# Scanner output


@property_settings(30)
@given(
    seed=seeds,
    shape=shapes,
    correction=st.one_of(st.none(), st.tuples(st.floats(0.5, 2.0), st.floats(-0.1, 0.1))),
    with_glare=st.booleans(),
)
def test_scan_xyz_to_rgb_matches_numpy(metal, seed, shape, correction, with_glare) -> None:
    rng = np.random.default_rng(seed)
    log_xyz = rng.uniform(-4, 0.2, size=(*shape, 3))
    matrix = rng.uniform(-1, 2, size=(3, 3))
    glare = rng.uniform(0, 0.5, size=(*shape, 3))
    glare_xyz = rng.uniform(0, 0.01, size=3)

    xyz = 10 ** log_xyz
    if correction is not None:
        y = xyz[:, :, 1]
        xyz = xyz * (np.clip(correction[0] * y + correction[1], 0, 1) / (y + 1e-10))[:, :, None]
    if with_glare:
        xyz = xyz + glare[:, :, 0:1] * glare_xyz
    expected = xyz @ matrix.T

    with metal.session():
        result = ops.scan_xyz_to_rgb(
            metal, metal.upload(log_xyz), matrix, correction=correction,
            glare=metal.upload(glare) if with_glare else None, glare_xyz=glare_xyz,
        ).to_numpy()
    assert_close(result, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("color_space", COLOR_SPACES)
def test_encode_output_matches_colour_for_every_kernel_transfer_function(metal, color_space) -> None:
    transfer = _output_transfer(color_space)
    if transfer is None:
        pytest.skip(f"{color_space} is encoded by colour on both backends")
    rgb = random_image(10, (48, 48), -0.2, 1.3)
    rgb[0, :8, :] = np.linspace(0.0, 0.006, 8)[:, None]  # around the sRGB linear segment
    expected = np.clip(
        colour.RGB_to_RGB(rgb, color_space, color_space, apply_cctf_decoding=False, apply_cctf_encoding=True), 0, 1
    )
    matrix = np.asarray(colour.RGB_to_RGB(
        np.eye(3), color_space, color_space, apply_cctf_decoding=False, apply_cctf_encoding=False
    )).T
    result = run(metal, ops.encode_output, rgb, matrix=matrix, transfer=transfer)
    np.testing.assert_allclose(result, expected, atol=5e-6)


def test_output_transfer_only_claims_functions_the_kernel_implements() -> None:
    assert _output_transfer("sRGB") == ops.TRANSFER_SRGB
    assert _output_transfer("Display P3") == ops.TRANSFER_SRGB
    assert _output_transfer("ACES2065-1") == ops.TRANSFER_LINEAR
    for color_space in ("DCI-P3", "Adobe RGB (1998)", "ITU-R BT.2020", "ProPhoto RGB"):
        assert _output_transfer(color_space) is None


def test_encode_output_without_transfer_only_clips(metal) -> None:
    rgb = random_image(11, (8, 8), -1, 2)
    assert_close(run(metal, ops.encode_output, rgb), np.clip(rgb, 0, 1))
    assert_close(run(metal, ops.encode_output, rgb, clip=False), rgb)
