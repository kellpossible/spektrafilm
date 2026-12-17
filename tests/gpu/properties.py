"""Hypothesis settings and strategies for the property-based Metal tests.

The generated inputs are the same on every run, so results are repeatable.
Set ``SPEKTRAFILM_GPU_EXPLORE=<factor>`` to draw fresh random inputs instead
and multiply the number of examples by ``factor``.
"""

from __future__ import annotations

import os

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

from .pipeline_cases import COLOR_SPACES, FILM_STOCKS, IMAGE_RECIPES, PRINT_PAPERS, Case

_EXPLORE_FACTOR = int(os.environ.get("SPEKTRAFILM_GPU_EXPLORE", "0") or 0)


def property_settings(max_examples: int) -> settings:
    """Hypothesis settings for comparisons that run GPU kernels."""
    return settings(
        max_examples=max_examples * max(_EXPLORE_FACTOR, 1),
        derandomize=_EXPLORE_FACTOR == 0,
        deadline=None,
        database=None,
        suppress_health_check=list(HealthCheck),
    )



def _triple(elements):
    return st.tuples(elements, elements, elements)


def _maybe(elements, default):
    """Mostly keep a default, so each example changes a handful of settings."""
    return st.one_of(st.just(default), elements)


@st.composite
def parameter_overrides(draw) -> dict:
    """A random but valid set of simulation settings.

    Each group is independently either left at its defaults or randomised,
    over ranges wider than the GUI offers.
    """
    overrides: dict = {}

    def group(probability=0.5):
        return draw(st.floats(0, 1)) < probability

    if group():
        overrides["camera.exposure_compensation_ev"] = draw(st.floats(-4.0, 4.0))
    if group():
        overrides["camera.auto_exposure"] = True
        overrides["camera.auto_exposure_method"] = draw(st.sampled_from(["center_weighted", "median"]))
    if group(0.3):
        overrides["camera.lens_blur_um"] = draw(st.floats(0.0, 40.0))
    if group(0.3):
        overrides["camera.filter_uv"] = (draw(st.sampled_from([0.0, 1.0])), draw(st.floats(380, 430)), 8.0)
        overrides["camera.filter_ir"] = (draw(st.sampled_from([0.0, 1.0])), draw(st.floats(640, 720)), 15.0)
    if group(0.3):
        overrides["settings.rgb_to_raw_method"] = "mallett2019"
    if group(0.4):
        overrides["io.input_color_space"] = draw(st.sampled_from(COLOR_SPACES))
        overrides["io.input_cctf_decoding"] = draw(st.booleans())
    if group(0.4):
        overrides["io.output_color_space"] = draw(st.sampled_from(COLOR_SPACES))
        overrides["io.output_cctf_encoding"] = draw(st.booleans())
    if group(0.3):
        overrides["io.scan_film"] = True
    if group(0.2):
        overrides["io.upscale_factor"] = draw(st.sampled_from([0.5, 1.5, 2.0]))

    if group():
        overrides["film_render.halation.active"] = draw(st.booleans())
        overrides["film_render.halation.strength"] = draw(_triple(_maybe(st.floats(0.0, 0.3), 0.0)))
        overrides["film_render.halation.size_um"] = draw(_triple(st.floats(0.0, 300.0)))
        overrides["film_render.halation.scattering_strength"] = draw(_triple(_maybe(st.floats(0.0, 0.3), 0.0)))
        overrides["film_render.halation.scattering_size_um"] = draw(_triple(st.floats(0.0, 60.0)))
    if group():
        overrides["film_render.dir_couplers.active"] = draw(st.booleans())
        overrides["film_render.dir_couplers.amount"] = draw(st.floats(0.0, 2.0))
        overrides["film_render.dir_couplers.diffusion_interlayer"] = draw(st.floats(0.0, 4.0))
        overrides["film_render.dir_couplers.diffusion_size_um"] = draw(_maybe(st.floats(0.0, 60.0), 0.0))
        overrides["film_render.dir_couplers.high_exposure_shift"] = draw(st.floats(0.0, 1.0))
    if group(0.3):
        overrides["film_render.density_curve_gamma"] = draw(st.floats(0.5, 2.0))
        overrides["print_render.density_curve_gamma"] = draw(st.floats(0.5, 2.0))

    if group():
        overrides["enlarger.print_exposure"] = draw(st.floats(0.25, 4.0))
        overrides["enlarger.print_exposure_compensation"] = draw(st.booleans())
        overrides["enlarger.normalize_print_exposure"] = draw(st.booleans())
        overrides["enlarger.y_filter_shift"] = draw(st.floats(-30.0, 30.0))
        overrides["enlarger.m_filter_shift"] = draw(st.floats(-30.0, 30.0))
    if group(0.3):
        overrides["enlarger.preflash_exposure"] = draw(st.floats(0.0, 0.2))
        overrides["enlarger.preflash_y_filter_shift"] = draw(st.floats(-20.0, 20.0))
        overrides["enlarger.preflash_m_filter_shift"] = draw(st.floats(-20.0, 20.0))
    if group(0.15):
        overrides["enlarger.diffusion_filter"] = (
            draw(st.sampled_from([0.125, 0.25, 0.5, 1.0])), draw(st.floats(0.2, 1.5)), draw(st.floats(0.2, 2.0))
        )

    if group():
        overrides["scanner.lens_blur"] = draw(_maybe(st.floats(0.0, 3.0), 0.0))
        overrides["scanner.unsharp_mask"] = (draw(st.floats(0.0, 3.0)), draw(st.floats(0.0, 2.0)))
    if group(0.3):
        overrides["scanner.black_correction"] = draw(st.booleans())
        overrides["scanner.white_correction"] = draw(st.booleans())
        overrides["scanner.black_level"] = draw(st.floats(0.0, 0.05))
        overrides["scanner.white_level"] = draw(st.floats(0.9, 1.0))

    if group():
        overrides["settings.use_enlarger_lut"] = draw(st.booleans())
        overrides["settings.use_scanner_lut"] = draw(st.booleans())
        overrides["settings.lut_resolution"] = draw(st.sampled_from([5, 9, 17, 33]))
    return overrides


@st.composite
def cases(draw, *, stochastic: bool = False) -> Case:
    # at least two pixels wide after a 0.5x rescale: the CPU pipeline treats
    # one-pixel-wide images as a single pixel and fails on taller ones
    shape = (draw(st.integers(4, 72)), draw(st.integers(4, 72)))
    return Case(
        film=draw(st.sampled_from(FILM_STOCKS)),
        paper=draw(st.sampled_from(PRINT_PAPERS)),
        shape=shape,
        recipe=draw(st.sampled_from(IMAGE_RECIPES)),
        seed=draw(st.integers(0, 2 ** 16)),
        level=draw(st.sampled_from([0.02, 0.184, 0.5, 2.0])),
        pixel_size_um=draw(st.sampled_from([4.0, 9.0, 25.0, 60.0])),
        stochastic=stochastic,
        overrides=draw(parameter_overrides()),
    )
