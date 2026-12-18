"""Selection of the compute backend, on machines with or without Metal."""

from __future__ import annotations

import builtins
import sys

import numpy as np
import pytest

import spektrafilm.gpu.metal as metal_module
import spektrafilm.runtime.backends as backends_module
from spektrafilm.runtime.backends import CPU_BACKEND, resolve_compute_backend
from spektrafilm.runtime.params_builder import digest_params, init_params
from spektrafilm.runtime.params_schema import SettingsParams
from spektrafilm.runtime.pipeline import SimulationPipeline
from spektrafilm.runtime.process import simulate
from spektrafilm.runtime.services import ResizingService, SpectralLUTService
from spektrafilm.runtime.stages import FilmingStage, PrintingStage, ScanningStage

pytestmark = pytest.mark.unit


@pytest.fixture
def forget_metal_context(monkeypatch):
    """Make get_context() probe the machine again instead of using its cached result."""
    monkeypatch.setattr(metal_module, "_CONTEXT", None)
    monkeypatch.setattr(metal_module, "_CONTEXT_ERROR", None)


def test_cpu_is_the_default_backend() -> None:
    assert SettingsParams().compute_backend == "cpu"
    pipeline = SimulationPipeline(digest_params(init_params()))
    assert pipeline.compute_backend == "cpu"
    assert type(pipeline._filming_stage) is FilmingStage  # pylint: disable=protected-access
    assert type(pipeline._printing_stage) is PrintingStage  # pylint: disable=protected-access
    assert type(pipeline._scanning_stage) is ScanningStage  # pylint: disable=protected-access
    assert type(pipeline._resize_service) is ResizingService  # pylint: disable=protected-access


def test_metal_backend_brings_its_own_resizing_service() -> None:
    pytest.importorskip("Metal")
    if metal_module.metal_unavailable_reason() is not None:
        pytest.skip("Metal is not available")
    from spektrafilm.gpu.stages import MetalResizingService

    params = init_params()
    params.settings.compute_backend = "metal"
    pipeline = SimulationPipeline(digest_params(params))

    assert type(pipeline._resize_service) is MetalResizingService  # pylint: disable=protected-access
    # the stages size their blurs with the service that rescaled the image
    assert pipeline._filming_stage._resize_service is pipeline._resize_service  # pylint: disable=protected-access


def test_cpu_backend_does_not_load_metal() -> None:
    assert resolve_compute_backend("cpu") is CPU_BACKEND
    image = np.ones((2, 2, 3))
    assert CPU_BACKEND.to_numpy(image) is image
    with CPU_BACKEND.session():
        pass


def test_unknown_backend_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown compute backend 'cuda'"):
        resolve_compute_backend("cuda")
    params = init_params()
    params.settings.compute_backend = "cuda"
    with pytest.raises(ValueError, match="Unknown compute backend"):
        simulate(np.full((4, 4, 3), 0.184), params)


def test_metal_falls_back_to_cpu_with_a_warning_when_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(backends_module, "metal_unavailable_reason", lambda: "no Metal device was found")
    with pytest.warns(RuntimeWarning, match="Metal compute backend is not available.*no Metal device"):
        backend = resolve_compute_backend("metal")
    assert backend is CPU_BACKEND


def test_simulation_requesting_metal_runs_on_cpu_when_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(backends_module, "metal_unavailable_reason", lambda: "Metal is only available on macOS")
    image = np.full((6, 8, 3), 0.184)
    cpu_params = init_params()
    cpu_params.debug.deactivate_stochastic_effects = True
    metal_params = init_params()
    metal_params.debug.deactivate_stochastic_effects = True
    metal_params.settings.compute_backend = "metal"

    expected = simulate(image, cpu_params)
    with pytest.warns(RuntimeWarning, match="using the CPU instead"):
        pipeline = SimulationPipeline(digest_params(metal_params))
    assert pipeline.compute_backend == "cpu"
    np.testing.assert_array_equal(pipeline.process(image), expected)


def test_metal_is_unavailable_off_macos(monkeypatch, forget_metal_context) -> None:
    del forget_metal_context
    monkeypatch.setattr(sys, "platform", "linux")
    assert metal_module.metal_unavailable_reason() == "Metal is only available on macOS"
    assert metal_module.metal_available() is False
    with pytest.raises(metal_module.MetalUnavailableError):
        metal_module.get_context()


def test_metal_is_unavailable_without_pyobjc(monkeypatch, forget_metal_context) -> None:
    del forget_metal_context
    real_import = builtins.__import__

    def import_without_metal(name, *args, **kwargs):
        if name == "Metal":
            raise ImportError("No module named 'Metal'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delitem(sys.modules, "Metal", raising=False)
    monkeypatch.setattr(builtins, "__import__", import_without_metal)
    assert metal_module.metal_unavailable_reason() == "the pyobjc-framework-Metal package is not installed"


def test_metal_availability_is_only_probed_once(monkeypatch, forget_metal_context) -> None:
    del forget_metal_context
    calls = []

    def failing_import():
        calls.append(1)
        raise metal_module.MetalUnavailableError("no Metal device was found")

    monkeypatch.setattr(metal_module, "_import_metal", failing_import)
    assert metal_module.metal_unavailable_reason() == "no Metal device was found"
    assert metal_module.metal_unavailable_reason() == "no Metal device was found"
    assert len(calls) == 1


def test_shader_sources_are_packaged() -> None:
    source = metal_module.load_shader_source()
    for kernel in ("gaussian_blur_pass", "interp_curves", "lut3d_pchip", "spectral_transmission", "grain_sublayers"):
        assert f"kernel void {kernel}(" in source


def _mix(matrix):
    def calculation(density):
        return np.log10(10 ** -(density @ matrix.T) + 1e-10)
    return calculation


def test_spectral_lut_matches_the_lut_of_spectral_compute() -> None:
    calculation = _mix(np.array([[1.0, 0.2, 0.1], [0.1, 1.0, 0.2], [0.2, 0.1, 1.0]]))
    data = np.random.default_rng(0).uniform(0, 2, size=(6, 6, 3))
    reference_service = SpectralLUTService(9)
    reference_service.spectral_compute(
        data, calculation, 0.0, 2.0, use_lut=True, use_enlarger_lut_memory=True
    )

    service = SpectralLUTService(9)
    lut = service.spectral_lut(calculation, 0.0, 2.0, memory='enlarger')

    assert lut.shape == (9, 9, 9, 3)
    np.testing.assert_array_equal(lut, reference_service.enlarger_lut_memory)
    assert service.enlarger_lut_memory is lut
    assert service.scanner_lut_memory is None


def test_spectral_lut_is_reused_until_the_calculation_changes() -> None:
    service = SpectralLUTService(5)
    first_calculation = _mix(np.eye(3))
    second_calculation = _mix(np.eye(3) * 1.5)

    enlarger_lut = service.spectral_lut(first_calculation, 0.0, 2.0, memory='enlarger')
    scanner_lut = service.spectral_lut(second_calculation, 0.0, 2.0, memory='scanner')

    assert service.spectral_lut(first_calculation, 0.0, 2.0, memory='enlarger') is enlarger_lut
    assert service.spectral_lut(second_calculation, 0.0, 2.0, memory='scanner') is scanner_lut
    replaced = service.spectral_lut(second_calculation, 0.0, 2.0, memory='enlarger')
    assert replaced is not enlarger_lut
    np.testing.assert_array_equal(replaced, scanner_lut)
    assert service.scanner_lut_memory is scanner_lut


def test_spectral_lut_rejects_unknown_memory() -> None:
    with pytest.raises(ValueError, match="memory must be 'enlarger' or 'scanner'"):
        SpectralLUTService(5).spectral_lut(_mix(np.eye(3)), 0.0, 2.0, memory='film')
