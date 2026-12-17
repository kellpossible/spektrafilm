"""Building blocks for comparing the Metal pipeline with the CPU pipeline."""

from __future__ import annotations

import copy
import functools
import warnings
from dataclasses import dataclass, field

import numpy as np
from spektrafilm.model.stocks import FilmStocks, PrintPapers
from spektrafilm.runtime.params_builder import digest_params, init_params
from spektrafilm.runtime.process import Simulator

FILM_STOCKS = tuple(stock.value for stock in FilmStocks)
PRINT_PAPERS = tuple(paper.value for paper in PrintPapers)
COLOR_SPACES = ("sRGB", "DCI-P3", "Display P3", "Adobe RGB (1998)", "ITU-R BT.2020", "ProPhoto RGB", "ACES2065-1")
IMAGE_RECIPES = ("noise", "gradient", "patches", "highlights", "dark", "flat")


@dataclass(frozen=True)
class Case:
    """One simulation: profiles, an input image recipe and parameter overrides.

    ``overrides`` maps dotted parameter paths (``"camera.lens_blur_um"``) to
    values applied before the parameters are digested. ``pixel_size_um`` sets
    the film format so that spatial effects, which are defined in micrometres
    on the film, span a realistic number of pixels on small test images.
    """

    film: str = "kodak_portra_400"
    paper: str = "kodak_portra_endura"
    shape: tuple[int, int] = (40, 56)
    recipe: str = "noise"
    seed: int = 0
    level: float = 0.3
    pixel_size_um: float | None = 12.0
    stochastic: bool = False
    overrides: dict = field(default_factory=dict)

    def image(self) -> np.ndarray:
        return build_image(self.recipe, self.shape, self.seed, self.level)


def build_image(recipe: str, shape: tuple[int, int], seed: int, level: float) -> np.ndarray:
    """Synthetic linear RGB input, deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    height, width = shape
    if recipe == "noise":
        return rng.uniform(0.0, 2.0 * level, size=(height, width, 3))
    if recipe == "flat":
        return np.ones((height, width, 3)) * rng.uniform(0.2, 1.8, size=3) * level
    rows, columns = np.mgrid[0:height, 0:width]
    ramp = np.stack(
        [columns / max(width - 1, 1), rows / max(height - 1, 1), 1.0 - columns / max(width - 1, 1)], axis=-1
    )
    if recipe == "gradient":
        return ramp * 2.0 * level + 0.01 * level
    if recipe == "patches":
        colors = rng.uniform(0.0, 2.0 * level, size=(4, 4, 3))
        return colors[(rows * 4 // height), (columns * 4 // width)]
    if recipe == "highlights":
        image = ramp * level + rng.uniform(0.0, 0.1 * level, size=(height, width, 3))
        image[rng.uniform(size=(height, width)) < 0.03] = rng.uniform(20.0, 2000.0)  # specular highlights
        return image
    if recipe == "dark":
        image = rng.uniform(0.0, 1e-3 * level, size=(height, width, 3))
        image[rng.uniform(size=(height, width)) < 0.2] = 0.0
        image[0, 0] = (-1e-4, 1e-4, 0.0)  # slightly out of gamut, as raw developers can produce
        return image
    raise KeyError(recipe)


def _set_path(params, path: str, value) -> None:
    target = params
    *parents, name = path.split(".")
    for parent in parents:
        target = getattr(target, parent)
    if not hasattr(target, name):
        raise AttributeError(f"unknown parameter {path}")
    setattr(target, name, value)


@functools.lru_cache(maxsize=None)
def _initial_params(film: str, paper: str):
    return init_params(film_profile=film, print_profile=paper)


def build_params(case: Case, backend: str):
    params = copy.deepcopy(_initial_params(case.film, case.paper))
    params.camera.auto_exposure = False
    params.debug.deactivate_stochastic_effects = not case.stochastic
    for path, value in case.overrides.items():
        _set_path(params, path, value)
    if case.pixel_size_um is not None:
        # ResizingService: pixel size = film format / longest image edge, before any crop or upscale
        params.camera.film_format_mm = case.pixel_size_um * max(case.shape) / 1000.0
    params.settings.compute_backend = backend
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return digest_params(params)


def simulate_case(case: Case, backend: str, *, seed: int | None = 0) -> np.ndarray:
    """Run a case on one backend, checking that the requested backend was used."""
    simulator = Simulator(build_params(case, backend))
    assert simulator._pipeline.compute_backend == backend  # pylint: disable=protected-access
    if seed is not None:
        np.random.seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # LUT monotonicity notes, identical on both backends
        return simulator.process(case.image())


def compare_backends(case: Case) -> tuple[np.ndarray, np.ndarray]:
    return simulate_case(case, "cpu"), simulate_case(case, "metal")
