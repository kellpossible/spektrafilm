"""The whole Metal pipeline against the CPU pipeline, used as the reference."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

pytest.importorskip("hypothesis")  # property-based tests, installed with the dev extra

from hypothesis import given  # noqa: E402

from spektrafilm.gpu.metal import GpuImage
from spektrafilm.runtime.params_builder import init_params
from spektrafilm.runtime.process import Simulator, simulate

from .pipeline_cases import (
    COLOR_SPACES,
    FILM_STOCKS,
    PRINT_PAPERS,
    Case,
    build_params,
    compare_backends,
    simulate_case,
)
from .properties import cases, property_settings

pytestmark = pytest.mark.integration

# Final images are in [0, 1]. The Metal pipeline works in single precision, the
# CPU one in double; 2e-4 is a twentieth of an 8-bit step.
OUTPUT_ATOL = 2e-4
# Intermediate log exposures and densities are not clipped and span several units.
INTERMEDIATE_ATOL = 5e-4

SPATIAL_EFFECTS = {
    "camera.lens_blur_um": 6.0,
    "film_render.halation.strength": (0.1, 0.03, 0.01),
    "film_render.halation.scattering_strength": (0.02, 0.04, 0.08),
    "film_render.dir_couplers.diffusion_size_um": 15.0,
    "scanner.lens_blur": 0.8,
    "scanner.unsharp_mask": (0.9, 0.8),
}


def assert_backends_agree(case: Case, *, atol: float = OUTPUT_ATOL) -> np.ndarray:
    cpu, metal = compare_backends(case)
    assert metal.dtype == cpu.dtype == np.float64
    assert metal.shape == cpu.shape
    assert_same_undefined_pixels(metal, cpu, case)
    finite = np.isfinite(cpu) & np.isfinite(metal)
    worst = float(np.max(np.abs(metal - cpu)[finite])) if np.any(finite) else 0.0
    assert worst <= atol, f"backends differ by {worst:.3e} (allowed {atol:.1e}) for {case}"
    return cpu


def assert_same_undefined_pixels(metal: np.ndarray, cpu: np.ndarray, case: Case) -> None:
    """NaN pixels must coincide.

    colour's gamma encodings (Adobe RGB, DCI-P3) return NaN for negative, out
    of gamut, values on both backends. A linear value within single precision
    of zero can fall on either side, so a pixel may be NaN on one backend only
    if the other one encoded it to almost zero.
    """
    one_sided = np.isfinite(metal) != np.isfinite(cpu)
    if not np.any(one_sided):
        return
    defined = np.where(np.isfinite(cpu), cpu, metal)[one_sided]
    assert np.all(np.abs(defined) < 0.01), f"NaN on one backend only, next to {defined} for {case}"
    assert np.mean(one_sided) < 0.01, f"{np.mean(one_sided):.1%} of pixels are NaN on one backend only for {case}"


################################################################################
# Every profile


@pytest.mark.parametrize("film", FILM_STOCKS)
@pytest.mark.parametrize("recipe", ["gradient", "highlights"])
def test_every_film_stock_printed_matches_cpu(metal, film, recipe) -> None:
    del metal
    assert_backends_agree(Case(film=film, recipe=recipe, overrides=SPATIAL_EFFECTS))


@pytest.mark.parametrize("film", FILM_STOCKS)
def test_every_film_stock_scanned_directly_matches_cpu(metal, film) -> None:
    del metal
    assert_backends_agree(Case(film=film, recipe="patches", overrides={**SPATIAL_EFFECTS, "io.scan_film": True}))


@pytest.mark.parametrize("paper", PRINT_PAPERS)
@pytest.mark.parametrize("film", ["kodak_gold_200", "kodak_vision3_500t", "fujifilm_pro_400h"])
def test_every_print_paper_matches_cpu(metal, film, paper) -> None:
    del metal
    assert_backends_agree(Case(film=film, paper=paper, recipe="gradient", overrides=SPATIAL_EFFECTS))


@pytest.mark.parametrize("film", FILM_STOCKS)
def test_every_film_stock_with_lookup_tables_matches_cpu(metal, film) -> None:
    """The GUI settings: spectral calculations through 17-point 3D LUTs."""
    del metal
    overrides = {
        **SPATIAL_EFFECTS,
        "settings.use_enlarger_lut": True,
        "settings.use_scanner_lut": True,
        "settings.lut_resolution": 17,
    }
    assert_backends_agree(Case(film=film, recipe="noise", overrides=overrides))


@pytest.mark.parametrize("film", ["kodak_portra_400", "fujifilm_velvia_100"])
@pytest.mark.parametrize("output_mode", ["output_film_log_raw", "output_film_density_cmy", "output_print_density_cmy"])
def test_intermediate_outputs_match_cpu(metal, film, output_mode) -> None:
    del metal
    overrides = {**SPATIAL_EFFECTS, "debug.debug_mode": "output", f"debug.{output_mode}": True}
    assert_backends_agree(Case(film=film, recipe="gradient", overrides=overrides), atol=INTERMEDIATE_ATOL)


################################################################################
# Random settings


@property_settings(150)
@given(case=cases())
def test_random_settings_and_images_match_cpu(metal, case) -> None:
    """Any film, paper, image and combination of settings, without grain and glare."""
    del metal
    assert_backends_agree(case)


@property_settings(40)
@given(case=cases())
def test_random_settings_match_cpu_at_the_film_density(metal, case) -> None:
    """The film stage alone, before printing and output encoding can hide differences."""
    del metal
    overrides = {**case.overrides, "debug.debug_mode": "output", "debug.output_film_density_cmy": True}
    assert_backends_agree(dataclasses.replace(case, overrides=overrides), atol=INTERMEDIATE_ATOL)


################################################################################
# Settings with their own code paths


@pytest.mark.parametrize("input_color_space", COLOR_SPACES)
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("method", ["hanatos2025", "mallett2019"])
def test_input_color_spaces_match_cpu(metal, input_color_space, decode, method) -> None:
    del metal
    overrides = {
        "io.input_color_space": input_color_space,
        "io.input_cctf_decoding": decode,
        "settings.rgb_to_raw_method": method,
        "camera.auto_exposure": True,  # the auto exposure gain is applied before decoding
    }
    assert_backends_agree(Case(recipe="gradient", level=0.4, overrides=overrides))


@pytest.mark.parametrize("output_color_space", COLOR_SPACES)
@pytest.mark.parametrize("encode", [False, True])
def test_output_color_spaces_match_cpu(metal, output_color_space, encode) -> None:
    del metal
    overrides = {"io.output_color_space": output_color_space, "io.output_cctf_encoding": encode}
    assert_backends_agree(Case(recipe="patches", overrides=overrides))


@pytest.mark.parametrize("shape", [(300, 420), (513, 257), (64, 700)])
@pytest.mark.parametrize("method", ["center_weighted", "median"])
def test_auto_exposure_of_images_larger_than_its_preview_matches_cpu(metal, shape, method) -> None:
    del metal
    overrides = {"camera.auto_exposure": True, "camera.auto_exposure_method": method}
    assert_backends_agree(Case(shape=shape, recipe="highlights", level=0.05, overrides=overrides))


@pytest.mark.parametrize("black, white", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("film, scan_film", [("kodak_portra_400", False), ("fujifilm_provia_100f", True)])
def test_black_and_white_point_correction_matches_cpu(metal, film, scan_film, black, white) -> None:
    del metal
    overrides = {
        "io.scan_film": scan_film,
        "scanner.black_correction": black,
        "scanner.white_correction": white,
        "scanner.black_level": 0.02,
        "scanner.white_level": 0.95,
    }
    assert_backends_agree(Case(film=film, recipe="gradient", overrides=overrides))


def test_print_diffusion_filter_matches_cpu(metal) -> None:
    """The diffusion filter runs through the CPU convolution on both backends."""
    del metal
    overrides = {"enlarger.diffusion_filter": (0.5, 1.0, 1.0)}
    cpu = assert_backends_agree(Case(recipe="highlights", overrides=overrides))
    without = simulate_case(Case(recipe="highlights"), "cpu")
    assert np.abs(cpu - without).max() > 1e-3  # the filter is doing something


@pytest.mark.parametrize("crop_size", [(0.5, 0.3), (0.2, 0.2)])
@pytest.mark.parametrize("upscale_factor", [1.0, 0.5, 2.0])
def test_crop_and_upscale_match_cpu(metal, crop_size, upscale_factor) -> None:
    del metal
    overrides = {
        **SPATIAL_EFFECTS,
        "io.crop": True,
        "io.crop_center": (0.4, 0.6),
        "io.crop_size": crop_size,
        "io.upscale_factor": upscale_factor,
        "camera.auto_exposure": True,
    }
    assert_backends_agree(Case(shape=(60, 90), recipe="gradient", overrides=overrides))


def test_upscaling_runs_on_the_gpu(metal, monkeypatch) -> None:
    del metal
    import spektrafilm.runtime.services.resize as resize_module

    case = Case(shape=(40, 60), recipe="gradient", overrides={**SPATIAL_EFFECTS, "io.upscale_factor": 2.0})
    expected = simulate_case(case, "cpu")

    def cpu_rescale(*args, **kwargs):
        raise AssertionError("the image was upscaled on the CPU")

    monkeypatch.setattr(resize_module, "rescale", cpu_rescale)
    result = simulate_case(case, "metal")

    assert result.shape == (80, 120, 3)
    np.testing.assert_allclose(result, expected, atol=OUTPUT_ATOL)


@pytest.mark.parametrize(
    ("shape", "upscale_factor"),
    [((40, 60), 0.5), ((3, 60), 2.0), ((60, 2), 1.5)],
    ids=["scaling-down", "few-rows", "few-columns"],
)
def test_sizes_the_upscale_kernel_does_not_support_are_rescaled_on_the_cpu(metal, monkeypatch, shape, upscale_factor) -> None:
    del metal
    import spektrafilm.runtime.services.resize as resize_module

    case = Case(shape=shape, recipe="gradient", overrides={"io.upscale_factor": upscale_factor})
    expected = simulate_case(case, "cpu")
    calls = []
    cpu_rescale = resize_module.rescale
    monkeypatch.setattr(resize_module, "rescale", lambda *args, **kwargs: calls.append(args[1]) or cpu_rescale(*args, **kwargs))

    result = simulate_case(case, "metal")

    assert calls == [upscale_factor]
    np.testing.assert_allclose(result, expected, atol=OUTPUT_ATOL)


@pytest.mark.parametrize("color_space", ["sRGB", "ITU-R BT.2020"])
def test_upscaling_an_encoded_input_matches_cpu(metal, color_space) -> None:
    """The CPU upscales the encoded values and decodes them afterwards."""
    del metal
    overrides = {
        "io.upscale_factor": 1.5,
        "io.input_color_space": color_space,
        "io.input_cctf_decoding": True,
        "camera.auto_exposure": True,
    }
    assert_backends_agree(Case(shape=(40, 60), recipe="gradient", overrides=overrides))


@pytest.mark.parametrize("upscale_factor", [1.5, 2.0, 3.0])
def test_upscaling_keeps_the_pixel_size_of_the_cpu(metal, upscale_factor) -> None:
    """Blurs, halation and grain are sized in micrometres of film."""
    del metal
    def pixel_size_um(backend: str, factor: float) -> float:
        case = Case(shape=(40, 60), recipe="gradient", overrides={"io.upscale_factor": factor})
        simulator = Simulator(build_params(case, backend))
        simulator.process(case.image())
        return simulator._pipeline._resize_service.pixel_size_um  # pylint: disable=protected-access

    assert pixel_size_um("metal", upscale_factor) == pixel_size_um("cpu", upscale_factor)
    # more pixels over the same piece of film
    assert pixel_size_um("metal", upscale_factor) == pytest.approx(pixel_size_um("metal", 1.0) / upscale_factor)


def test_single_pixel_image_matches_cpu(metal) -> None:
    """The CPU integrates the spectrum of a single pixel directly instead of using the LUT."""
    del metal
    assert_backends_agree(Case(shape=(1, 1), recipe="flat"))


def test_injected_film_density_matches_cpu(metal) -> None:
    del metal
    density = np.random.default_rng(0).uniform(0.0, 2.0, size=(24, 32, 3))
    results = {}
    for backend in ("cpu", "metal"):
        case = Case(overrides={"debug.debug_mode": "inject", "debug.inject_film_density_cmy": True})
        results[backend] = Simulator(build_params(case, backend)).process(density)
    np.testing.assert_allclose(results["metal"], results["cpu"], atol=OUTPUT_ATOL)


def test_updating_parameters_switches_backend_and_keeps_matching(metal) -> None:
    del metal
    case = Case(recipe="gradient", overrides={"settings.use_enlarger_lut": True, "settings.use_scanner_lut": True})
    simulator = Simulator(build_params(case, "cpu"))
    cpu = simulator.process(case.image())
    simulator.update_params(build_params(case, "metal"))
    assert simulator._pipeline.compute_backend == "metal"  # pylint: disable=protected-access
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        metal_result = simulator.process(case.image())
    np.testing.assert_allclose(metal_result, cpu, atol=OUTPUT_ATOL)
    brighter = dataclasses.replace(case, overrides={**case.overrides, "camera.exposure_compensation_ev": 1.0})
    simulator.update_params(build_params(brighter, "metal"))
    np.testing.assert_allclose(simulator.process(case.image()), simulate_case(brighter, "cpu"), atol=OUTPUT_ATOL)


def test_lookup_tables_are_built_once_and_reused_between_runs(metal) -> None:
    del metal
    case = Case(recipe="gradient", overrides={"settings.use_enlarger_lut": True, "settings.use_scanner_lut": True})
    simulator = Simulator(build_params(case, "metal"))
    lut_service = simulator._pipeline._lut_service  # pylint: disable=protected-access
    first = simulator.process(case.image())
    enlarger_lut, scanner_lut = lut_service.enlarger_lut_memory, lut_service.scanner_lut_memory
    assert enlarger_lut is not None and scanner_lut is not None
    assert not np.array_equal(enlarger_lut, scanner_lut)

    second = simulator.process(case.image())
    assert lut_service.enlarger_lut_memory is enlarger_lut
    assert lut_service.scanner_lut_memory is scanner_lut
    np.testing.assert_array_equal(second, first)

    # as on the CPU, the tables survive a parameter update that does not affect them
    brighter = dataclasses.replace(case, overrides={**case.overrides, "camera.exposure_compensation_ev": 0.5})
    simulator.update_params(build_params(brighter, "metal"))
    simulator.process(case.image())
    assert simulator._pipeline._lut_service.scanner_lut_memory is scanner_lut  # pylint: disable=protected-access


def test_simulate_returns_a_numpy_image_and_leaves_no_gpu_memory_pooled(metal) -> None:
    params = init_params()
    params.settings.compute_backend = "metal"
    result = simulate(np.full((12, 16, 3), 0.184), params)
    assert isinstance(result, np.ndarray) and not isinstance(result, GpuImage)
    assert result.shape == (12, 16, 3)
    assert np.all((result >= 0) & (result <= 1))
    assert not metal._pool  # pylint: disable=protected-access
