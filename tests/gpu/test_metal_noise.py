"""Statistics of the Metal random effects (grain, glare) against the CPU ones.

The two backends draw from different random streams, so images cannot be
compared pixel by pixel. Instead the distributions are compared: against the
moments the grain model predicts, against the CPU samplers, and for the whole
film stage against the CPU pipeline on uniform patches.

The Metal streams are seeded, so the Metal side of every comparison is
deterministic. The CPU's numba samplers (``fast_stats``) cannot be seeded, so
comparisons against them are sized to leave at least five standard errors of
margin.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from spektrafilm.gpu import ops
from spektrafilm.model.grain import layer_particle_model
from spektrafilm.utils.fast_stats import fast_lognormal_from_mean_std

from .pipeline_cases import Case, simulate_case

pytestmark = pytest.mark.integration

SIZE = 512
SAMPLES = SIZE * SIZE
UNIFORMITY = 0.97
DENSITY_MAX = 2.0


def standard_error_of_mean(values: np.ndarray) -> np.ndarray:
    return values.std(axis=(0, 1)) / np.sqrt(values.shape[0] * values.shape[1])


def particle_grain(metal, particles: float, probability: float, seed: int) -> np.ndarray:
    """Grain of a uniform patch developed with the given probability, three independent channels."""
    density = np.full((SIZE, SIZE, 3), DENSITY_MAX * probability, dtype=np.float32)
    with metal.session():
        return ops.grain_simple(
            metal, metal.upload(density), density_min=0.0, density_max=DENSITY_MAX,
            particles=particles, uniformity=UNIFORMITY, sub_layers=1, seed=seed,
        ).to_numpy()


################################################################################
# Particle model


# particle counts on both sides of every branch of the samplers: direct
# simulation (< 25 trials), inversion, and the normal approximations
@pytest.mark.parametrize("particles", [3.0, 20.0, 24.0, 26.0, 60.0, 400.0, 30000.0])
@pytest.mark.parametrize("probability", [0.01, 0.2, 0.5, 0.9, 0.99])
def test_particle_grain_has_the_mean_and_variance_of_the_model(metal, particles, probability) -> None:
    """Poisson seeds thinned by development: mean = density, variance = od^2 * saturation * n * p."""
    grain = particle_grain(metal, particles, probability, seed=20240 + int(particles))
    saturation = 1.0 - probability * UNIFORMITY * (1.0 - 1e-6)
    variance = (DENSITY_MAX / particles) ** 2 * saturation * particles * probability
    z_score = (grain.mean(axis=(0, 1)) - DENSITY_MAX * probability) / np.sqrt(variance / SAMPLES)
    assert np.all(np.abs(z_score) < 5.0), f"mean is off by {z_score} standard errors"
    np.testing.assert_allclose(grain.var(axis=(0, 1)), variance, rtol=0.05)


@pytest.mark.parametrize("particles", [8.0, 40.0, 150.0, 2500.0])
@pytest.mark.parametrize("probability", [0.05, 0.4, 0.8])
def test_particle_grain_matches_the_exact_cpu_sampler(metal, particles, probability) -> None:
    grain = particle_grain(metal, particles, probability, seed=7)[..., 0]
    reference = layer_particle_model(
        np.full((SIZE, SIZE), DENSITY_MAX * probability), density_max=DENSITY_MAX,
        n_particles_per_pixel=particles, grain_uniformity=UNIFORMITY, seed=11, use_fast_stats=False,
    )
    standard_error = np.hypot(grain.std(), reference.std()) / np.sqrt(SAMPLES)
    assert abs(grain.mean() - reference.mean()) < 5.0 * standard_error
    assert grain.std() == pytest.approx(reference.std(), rel=0.02)
    # the same values are reachable: grain is quantised in units of one particle
    step = DENSITY_MAX / particles * (1.0 - probability * UNIFORMITY * (1.0 - 1e-6))
    np.testing.assert_allclose(grain / step, np.round(grain / step), atol=2e-3 * max(grain.max() / step, 1.0))


@pytest.mark.parametrize("particles", [40.0, 150.0, 2500.0])
@pytest.mark.parametrize("probability", [0.05, 0.4, 0.8])
def test_particle_grain_matches_the_fast_cpu_sampler(metal, particles, probability) -> None:
    """Same sampling algorithms as ``fast_stats``, compared away from the high-probability
    inversion case, where the CPU's ``(1 - p)**n`` underflows and overestimates density."""
    grain = particle_grain(metal, particles, probability, seed=8)[..., 0]
    reference = layer_particle_model(
        np.full((SIZE, SIZE), DENSITY_MAX * probability), density_max=DENSITY_MAX,
        n_particles_per_pixel=particles, grain_uniformity=UNIFORMITY, use_fast_stats=True,
    )
    standard_error = np.hypot(grain.std(), reference.std()) / np.sqrt(SAMPLES)
    assert abs(grain.mean() - reference.mean()) < 5.0 * standard_error
    assert grain.std() == pytest.approx(reference.std(), rel=0.02)


def test_particle_grain_is_unbiased_where_the_fast_cpu_sampler_underflows(metal) -> None:
    particles, probability = 26.0, 0.99
    grain = particle_grain(metal, particles, probability, seed=9)[..., 0]
    expected = DENSITY_MAX * probability
    assert abs(grain.mean() - expected) < 5.0 * grain.std() / np.sqrt(SAMPLES)


def test_grain_sub_layers_are_averaged(metal) -> None:
    """``n_sub_layers`` independent layers: same mean, variance divided by the layer count."""
    density = np.full((SIZE, SIZE, 3), 1.0, dtype=np.float32)
    results = {}
    with metal.session():
        for sub_layers in (1, 4):
            results[sub_layers] = ops.grain_simple(
                metal, metal.upload(density), density_min=(0.05, 0.1, 0.0), density_max=2.2,
                particles=50.0, uniformity=UNIFORMITY, sub_layers=sub_layers, seed=3,
            ).to_numpy()
    for result in results.values():
        assert np.all(np.abs(result.mean(axis=(0, 1)) - 1.0) < 5.0 * standard_error_of_mean(result))
    np.testing.assert_allclose(results[4].var(axis=(0, 1)), results[1].var(axis=(0, 1)) / 4.0, rtol=0.05)


################################################################################
# Random streams


def test_random_streams_are_reproducible_and_depend_on_the_seed(metal) -> None:
    first = particle_grain(metal, 60.0, 0.4, seed=123)
    np.testing.assert_array_equal(particle_grain(metal, 60.0, 0.4, seed=123), first)
    assert np.mean(particle_grain(metal, 60.0, 0.4, seed=124) != first) > 0.5


def test_random_streams_are_independent_between_pixels_channels_and_seeds(metal) -> None:
    def correlation(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    with metal.session():
        noise = np.log(ops.lognormal_noise(metal, SIZE, SIZE, 1.0, 0.5, seed=42).to_numpy())
        other_seed = np.log(ops.lognormal_noise(metal, SIZE, SIZE, 1.0, 0.5, seed=43).to_numpy())
        other_stream = np.log(ops.lognormal_noise(metal, SIZE, SIZE, 1.0, 0.5, seed=42, stream=1).to_numpy())
    limit = 5.0 / np.sqrt(SAMPLES)
    red = noise[..., 0]
    assert abs(correlation(red[:, :-1], red[:, 1:])) < limit  # horizontal neighbours
    assert abs(correlation(red[:-1, :], red[1:, :])) < limit  # vertical neighbours
    assert abs(correlation(red[:-1, :-1], red[1:, 1:])) < limit  # diagonal neighbours
    assert abs(correlation(red, noise[..., 1])) < limit
    assert abs(correlation(red, noise[..., 2])) < limit
    assert abs(correlation(red, other_seed[..., 0])) < limit
    assert abs(correlation(red, other_stream[..., 0])) < limit


def test_grain_is_independent_between_pixels_and_channels(metal) -> None:
    """Both grain kernels: no pattern across rows, columns or colour channels."""
    def correlation(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    density = np.full((SIZE, SIZE, 3), 1.0, dtype=np.float32)
    curve = np.linspace(0.0, 2.0, 16)
    with metal.session():
        uploaded = metal.upload(density)
        simple = ops.grain_simple(
            metal, uploaded, density_min=0.0, density_max=2.0, particles=60.0,
            uniformity=UNIFORMITY, sub_layers=1, seed=31,
        ).to_numpy()
        layers = [
            ops.grain_sublayers(
                metal, uploaded, channel, curve, np.stack([curve * 0.5, curve * 0.3, curve * 0.2], axis=1),
                density_min=0.0, density_max=(1.0, 0.6, 0.4), particles=(30.0, 60.0, 120.0),
                uniformity=UNIFORMITY, seed=31,
            ).to_numpy()
            for channel in range(3)
        ]
    limit = 5.0 / np.sqrt(SAMPLES)
    for grain in (simple, *layers):
        for channel in range(3):
            plane = grain[..., channel]
            assert plane.std() > 0
            assert abs(correlation(plane[:, :-1], plane[:, 1:])) < limit
            assert abs(correlation(plane[:-1, :], plane[1:, :])) < limit
            assert abs(correlation(plane[:-8, :], plane[8:, :])) < limit
        assert abs(correlation(grain[..., 0], grain[..., 1])) < limit
        assert abs(correlation(grain[..., 1], grain[..., 2])) < limit
    # the sub-layers of different colour channels do not share their random numbers either
    for plane in range(3):
        assert abs(correlation(layers[0][..., plane], layers[1][..., plane])) < limit
        assert abs(correlation(layers[1][..., plane], layers[2][..., plane])) < limit
        assert abs(correlation(simple[..., plane], layers[0][..., plane])) < limit


def test_normal_variates_follow_the_normal_distribution(metal) -> None:
    """The normal draws behind every approximation, recovered from lognormal noise."""
    mu, sigma = ops.lognormal_parameters(1.0, 0.5)
    with metal.session():
        noise = ops.lognormal_noise(metal, SIZE, SIZE, 1.0, 0.5, seed=5).to_numpy()
    z = np.sort(((np.log(noise) - mu) / sigma).ravel())
    count = z.size
    assert abs(z.mean()) < 5.0 / np.sqrt(count)
    assert z.std() == pytest.approx(1.0, abs=0.005)
    # Kolmogorov-Smirnov distance to the standard normal distribution
    from scipy.special import ndtr  # pylint: disable=import-outside-toplevel

    distance = np.max(np.abs(ndtr(z) - (np.arange(count) + 0.5) / count))
    assert distance < 2.0 / np.sqrt(count)
    assert z[-1] > 4.0 and z[0] < -4.0  # the tails are populated


################################################################################
# Lognormal noise (glare and grain micro-structure)


@pytest.mark.parametrize("mean, std", [(0.03, 0.021), (1.0, 0.3), (1.0, 0.004), (5.0, 9.0)])
def test_lognormal_noise_matches_cpu_distribution(metal, mean, std) -> None:
    with metal.session():
        noise = ops.lognormal_noise(metal, SIZE, SIZE, mean, std, seed=77).to_numpy()
    reference = fast_lognormal_from_mean_std(np.full((SIZE, SIZE), mean), np.full((SIZE, SIZE), std))
    log_noise, log_reference = np.log(noise[..., 0]), np.log(reference)
    standard_error = np.hypot(log_noise.std(), log_reference.std()) / np.sqrt(SAMPLES)
    assert abs(log_noise.mean() - log_reference.mean()) < 5.0 * standard_error + 1e-6
    assert log_noise.std() == pytest.approx(log_reference.std(), rel=0.02)
    assert np.all(noise > 0)


def test_lognormal_noise_edge_cases_match_cpu(metal) -> None:
    with metal.session():
        constant = ops.lognormal_noise(metal, 8, 8, 0.25, 0.0, seed=1).to_numpy()
        non_positive_mean = ops.lognormal_noise(metal, 8, 8, 0.0, 0.5, seed=1).to_numpy()
        single_channel = ops.lognormal_noise(metal, 8, 8, 1.0, 0.5, channels=1, seed=1).to_numpy()
    shape = (8, 8)
    np.testing.assert_allclose(
        constant[..., 0], fast_lognormal_from_mean_std(np.full(shape, 0.25), np.zeros(shape)), rtol=1e-6
    )
    np.testing.assert_allclose(
        non_positive_mean[..., 0], fast_lognormal_from_mean_std(np.zeros(shape), np.full(shape, 0.5))
    )
    assert np.all(single_channel[..., 1:] == 0.0) and np.all(single_channel[..., 0] > 0.0)


################################################################################
# Film stage


def film_density(case: Case, backend: str) -> np.ndarray:
    overrides = {**case.overrides, "debug.debug_mode": "output", "debug.output_film_density_cmy": True}
    return simulate_case(dataclasses.replace(case, overrides=overrides), backend)


def block_means(patch: np.ndarray, block: int) -> np.ndarray:
    rows, columns = patch.shape[0] // block, patch.shape[1] // block
    blocks = patch[:rows * block, :columns * block].reshape(rows, block, columns, block, 3)
    return blocks.mean(axis=(1, 3)).reshape(-1, 3)


def assert_patch_statistics_agree(metal_result: np.ndarray, cpu_result: np.ndarray, *,
                                  mean_atol: float, spread_rtol: float, block: int = 16) -> None:
    """Compare the level and the spread of a uniform patch, per channel.

    The effects under test blur their noise, so neighbouring pixels are
    correlated. The error of the mean is therefore estimated from the means of
    blocks wider than any blur, and the spread is measured between the 16th
    and 84th percentiles, which is robust to the heavy tail of lognormal noise.
    """
    metal_patch, cpu_patch = metal_result[8:-8, 8:-8], cpu_result[8:-8, 8:-8]
    metal_blocks, cpu_blocks = block_means(metal_patch, block), block_means(cpu_patch, block)
    standard_error = np.hypot(metal_blocks.std(axis=0), cpu_blocks.std(axis=0)) / np.sqrt(metal_blocks.shape[0])
    mean_difference = np.abs(metal_patch.mean(axis=(0, 1)) - cpu_patch.mean(axis=(0, 1)))
    assert np.all(mean_difference < 6.0 * standard_error + mean_atol), (mean_difference, standard_error)

    def spread(patch: np.ndarray) -> np.ndarray:
        low, high = np.percentile(patch.reshape(-1, 3), (16, 84), axis=0)
        return high - low

    np.testing.assert_allclose(spread(metal_patch), spread(cpu_patch), rtol=spread_rtol)


GRAIN_FILMS = ["kodak_portra_400", "kodak_gold_200", "kodak_vision3_500t", "fujifilm_c200", "fujifilm_velvia_100"]


@pytest.mark.parametrize("film", GRAIN_FILMS)
@pytest.mark.parametrize("level", [0.02, 0.184, 1.5])
@pytest.mark.parametrize("pixel_size_um", [6.0, 30.0])
def test_film_grain_statistics_match_exact_cpu_grain(metal, film, level, pixel_size_um) -> None:
    """Sub-layer grain with dye cloud blur, micro-structure and final blur, on a uniform exposure."""
    del metal
    case = Case(
        film=film, shape=(160, 160), recipe="flat", level=level, pixel_size_um=pixel_size_um, stochastic=True,
        overrides={"film_render.dir_couplers.active": False, "film_render.halation.active": False},
    )
    cpu = film_density(dataclasses.replace(case, overrides={**case.overrides, "settings.use_fast_stats": False}), "cpu")
    metal_result = film_density(case, "metal")
    assert_patch_statistics_agree(metal_result, cpu, mean_atol=5e-4, spread_rtol=0.08)


@pytest.mark.parametrize("film", ["kodak_portra_400", "fujifilm_velvia_100"])
def test_film_grain_statistics_match_fast_cpu_grain(metal, film) -> None:
    del metal
    case = Case(
        film=film, shape=(272, 272), recipe="flat", level=0.184, pixel_size_um=20.0, stochastic=True,
        overrides={"film_render.dir_couplers.active": False, "settings.use_fast_stats": True},
    )
    # the fast CPU samplers are themselves up to ~1% off in dense areas
    assert_patch_statistics_agree(
        film_density(case, "metal"), film_density(case, "cpu"), mean_atol=0.01, spread_rtol=0.08
    )


@pytest.mark.parametrize("pixel_size_um", [0.7, 1.5])
@pytest.mark.parametrize("blur_dye_clouds_um", [1.0, 2.5])
def test_dye_cloud_blur_statistics_match_cpu_at_high_magnification(metal, pixel_size_um, blur_dye_clouds_um) -> None:
    """With only a few particles per pixel each one is a visible dye cloud, blurred by an
    amount that depends on the particle density of its sub-layer. At ordinary pixel sizes
    that blur is narrower than a pixel and does nothing."""
    del metal
    case = Case(
        shape=(272, 272), recipe="flat", level=0.184, pixel_size_um=pixel_size_um, stochastic=True,
        overrides={
            "film_render.dir_couplers.active": False,
            "film_render.halation.active": False,
            "film_render.grain.blur": 0.0,
            "film_render.grain.blur_dye_clouds_um": blur_dye_clouds_um,
            "film_render.grain.micro_structure": (0.0, 0.0),
            "settings.use_fast_stats": False,
        },
    )
    cpu, metal_result = film_density(case, "cpu"), film_density(case, "metal")
    unblurred = film_density(
        dataclasses.replace(case, overrides={**case.overrides, "film_render.grain.blur_dye_clouds_um": 0.0}), "cpu"
    )
    assert np.any(cpu[8:-8, 8:-8].std(axis=(0, 1)) < 0.8 * unblurred[8:-8, 8:-8].std(axis=(0, 1)))  # the blur matters
    assert_patch_statistics_agree(metal_result, cpu, mean_atol=2e-3, spread_rtol=0.08)
    np.testing.assert_allclose(
        metal_result[8:-8, 8:-8].std(axis=(0, 1)), cpu[8:-8, 8:-8].std(axis=(0, 1)), rtol=0.08
    )


def test_grain_micro_structure_statistics_match_cpu(metal) -> None:
    """Micro-structure only appears at extreme magnification, when pixels are smaller than
    the clumps; with very fine particles it is the only noise left in the film density."""
    del metal
    case = Case(
        shape=(272, 272), recipe="flat", level=0.184, pixel_size_um=0.2, stochastic=True,
        overrides={
            "film_render.dir_couplers.active": False,
            "film_render.halation.active": False,
            "film_render.grain.agx_particle_area_um2": 1e-6,
            "film_render.grain.micro_structure": (0.2, 30),
        },
    )
    cpu, metal_result = film_density(case, "cpu"), film_density(case, "metal")
    smooth = film_density(dataclasses.replace(case, stochastic=False), "cpu")
    relative_noise = cpu[8:-8, 8:-8].std(axis=(0, 1)) / smooth.mean(axis=(0, 1))
    assert np.all(relative_noise > 0.02)  # the clumping is what is being compared
    assert_patch_statistics_agree(metal_result, cpu, mean_atol=1e-4, spread_rtol=0.08)


@pytest.mark.parametrize("sub_layers", [1, 3])
def test_single_layer_grain_statistics_match_cpu(metal, sub_layers) -> None:
    del metal
    case = Case(
        shape=(160, 160), recipe="flat", level=0.184, pixel_size_um=10.0, stochastic=True,
        overrides={
            "film_render.dir_couplers.active": False,
            "film_render.grain.sublayers_active": False,
            "film_render.grain.n_sub_layers": sub_layers,
        },
    )
    assert_patch_statistics_agree(
        film_density(case, "metal"), film_density(case, "cpu"), mean_atol=5e-4, spread_rtol=0.08
    )


def test_grain_parameters_change_the_metal_grain_like_the_cpu_grain(metal) -> None:
    """Larger particles, and less blur, must raise granularity by the same factor on both backends."""
    del metal
    base = Case(
        shape=(160, 160), recipe="flat", level=0.184, pixel_size_um=10.0, stochastic=True,
        overrides={"film_render.dir_couplers.active": False, "settings.use_fast_stats": False},
    )
    variants = {
        "base": {},
        "large particles": {"film_render.grain.agx_particle_area_um2": 0.8},
        "no blur": {"film_render.grain.blur": 0.0, "film_render.grain.blur_dye_clouds_um": 0.0},
        "no micro-structure": {"film_render.grain.micro_structure": (0.0, 0.0)},
    }
    granularity = {
        name: {
            backend: film_density(
                dataclasses.replace(base, overrides={**base.overrides, **overrides}), backend
            )[8:-8, 8:-8].std(axis=(0, 1))
            for backend in ("cpu", "metal")
        }
        for name, overrides in variants.items()
    }
    for name in ("large particles", "no blur", "no micro-structure"):
        cpu_ratio = granularity[name]["cpu"] / granularity["base"]["cpu"]
        metal_ratio = granularity[name]["metal"] / granularity["base"]["metal"]
        np.testing.assert_allclose(metal_ratio, cpu_ratio, rtol=0.1, err_msg=name)
    assert np.all(granularity["large particles"]["metal"] > 1.5 * granularity["base"]["metal"])


def test_grain_is_reproducible_through_numpy_seed(metal) -> None:
    del metal
    case = Case(shape=(48, 48), recipe="flat", stochastic=True)
    first = simulate_case(case, "metal", seed=3)
    np.testing.assert_array_equal(simulate_case(case, "metal", seed=3), first)
    assert np.mean(simulate_case(case, "metal", seed=4) != first) > 0.5


################################################################################
# Full pipeline with grain and glare


@pytest.mark.parametrize("film, paper", [
    ("kodak_portra_400", "kodak_portra_endura"),
    ("kodak_gold_200", "kodak_supra_endura"),
    ("kodak_vision3_250d", "kodak_2383"),
])
@pytest.mark.parametrize("level", [0.05, 0.184, 0.6])
def test_print_with_grain_and_glare_matches_cpu_statistics(metal, film, paper, level) -> None:
    del metal
    case = Case(
        film=film, paper=paper, shape=(160, 160), recipe="flat", level=level, pixel_size_um=12.0,
        stochastic=True, overrides={"settings.use_fast_stats": False},
    )
    assert_patch_statistics_agree(
        simulate_case(case, "metal"), simulate_case(case, "cpu"), mean_atol=1e-3, spread_rtol=0.1
    )


@pytest.mark.parametrize("roughness, blur", [(0.7, 0.5), (0.3, 0.0), (0.9, 1.0)])
def test_print_glare_alone_matches_cpu_statistics(metal, roughness, blur) -> None:
    """Glare is the only random effect left: a strong, rough glare over a dark print."""
    del metal
    case = Case(
        shape=(400, 400), recipe="flat", level=0.02, stochastic=True,
        overrides={
            "film_render.grain.active": False,
            "print_render.glare.percent": 2.0,
            "print_render.glare.roughness": roughness,
            "print_render.glare.blur": blur,
            "io.output_cctf_encoding": False,
        },
    )
    cpu, metal_result = simulate_case(case, "cpu"), simulate_case(case, "metal")
    assert cpu[8:-8, 8:-8].std() > 1e-4  # glare is visible in the reference
    assert_patch_statistics_agree(metal_result, cpu, mean_atol=1e-5, spread_rtol=0.08)


def test_scanned_film_with_grain_matches_cpu_statistics(metal) -> None:
    del metal
    case = Case(
        film="fujifilm_provia_100f", shape=(160, 160), recipe="flat", level=0.184, pixel_size_um=12.0,
        stochastic=True, overrides={"io.scan_film": True, "settings.use_fast_stats": False},
    )
    assert_patch_statistics_agree(
        simulate_case(case, "metal"), simulate_case(case, "cpu"), mean_atol=1e-3, spread_rtol=0.1
    )
