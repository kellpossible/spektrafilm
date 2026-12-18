from __future__ import annotations

import threading

import numpy as np
import pytest

from spektrafilm.gpu import metal_available
from spektrafilm.runtime.api import Simulator, digest_params, init_params
from spektrafilm.utils.cancellation import SimulationCancelled, cancellable, raise_if_cancelled

pytestmark = pytest.mark.integration

_BACKENDS = ['cpu', pytest.param('metal', marks=pytest.mark.skipif(not metal_available(), reason='Metal is not available'))]


class _StopAfter:
    """Says to stop from the given check onwards, and counts the checks."""

    def __init__(self, checks_before_stopping: int | None) -> None:
        self.checks = 0
        self._checks_before_stopping = checks_before_stopping

    def __call__(self) -> bool:
        self.checks += 1
        return self._checks_before_stopping is not None and self.checks > self._checks_before_stopping


def _params(*, backend: str = 'cpu', scan_film: bool = False, stochastic: bool = False, halation: bool = True):
    params = init_params(film_profile='kodak_portra_400', print_profile='kodak_portra_endura')
    params.settings.compute_backend = backend
    params.io.scan_film = scan_film
    params.camera.auto_exposure = True
    params.film_render.halation.active = halation
    params.film_render.grain.active = stochastic
    params.print_render.glare.active = stochastic
    return digest_params(params)


def _image(size: int = 24) -> np.ndarray:
    rows, columns = np.mgrid[0:size, 0:size] / size
    return np.stack([0.05 + 0.4 * columns, 0.05 + 0.4 * rows, np.full((size, size), 0.2)], axis=-1)


def test_nothing_is_cancelled_outside_a_cancellable_block() -> None:
    raise_if_cancelled()

    with cancellable(lambda: False):
        raise_if_cancelled()


def test_a_cancellable_block_stops_at_the_next_check() -> None:
    stop = threading.Event()

    with cancellable(stop.is_set):
        raise_if_cancelled()
        stop.set()
        with pytest.raises(SimulationCancelled):
            raise_if_cancelled()

    # The request ends with the block.
    raise_if_cancelled()


def test_cancellable_blocks_nest_and_restore_the_outer_one() -> None:
    with cancellable(lambda: True):
        with cancellable(lambda: False):
            raise_if_cancelled()
        with pytest.raises(SimulationCancelled):
            raise_if_cancelled()


def test_a_request_to_stop_one_thread_does_not_stop_another() -> None:
    outcome: dict[str, object] = {}

    def other_thread() -> None:
        try:
            raise_if_cancelled()
            outcome['other'] = 'ran'
        except SimulationCancelled:
            outcome['other'] = 'cancelled'

    with cancellable(lambda: True):
        thread = threading.Thread(target=other_thread)
        thread.start()
        thread.join()

    assert outcome == {'other': 'ran'}


@pytest.mark.parametrize('backend', _BACKENDS)
@pytest.mark.parametrize('scan_film', [False, True], ids=['print', 'film-scan'])
def test_a_simulation_asked_to_stop_raises_instead_of_returning(backend: str, scan_film: bool) -> None:
    simulator = Simulator(_params(backend=backend, scan_film=scan_film))

    with cancellable(lambda: True), pytest.raises(SimulationCancelled):
        simulator.process(_image())


@pytest.mark.parametrize('backend', _BACKENDS)
def test_a_simulation_can_be_stopped_at_each_of_its_steps(backend: str) -> None:
    image = _image()
    simulator = Simulator(_params(backend=backend, stochastic=True))
    count = _StopAfter(None)
    with cancellable(count):
        simulator.process(image)
    # Between the stages of the pipeline at the least.
    assert count.checks >= 6

    for checks_before_stopping in range(count.checks):
        stop = _StopAfter(checks_before_stopping)
        with cancellable(stop), pytest.raises(SimulationCancelled):
            simulator.process(image)
        assert stop.checks == checks_before_stopping + 1


def _count_checks(params) -> int:
    count = _StopAfter(None)
    with cancellable(count):
        Simulator(params).process(_image())
    return count.checks


def test_the_slow_steps_of_the_cpu_pipeline_can_be_stopped_part_way() -> None:
    # Halation and grain work through the colour channels one at a time.
    without_halation = _count_checks(_params(halation=False))
    plain = _count_checks(_params())
    with_grain = _count_checks(_params(stochastic=True))

    # Halation and scattering, each per channel.
    assert plain == without_halation + 6
    # The three sublayers of each channel.
    assert with_grain == plain + 9


@pytest.mark.parametrize('backend', _BACKENDS)
def test_a_simulation_asked_to_stop_before_it_starts_does_no_work(backend: str, monkeypatch) -> None:
    simulator = Simulator(_params(backend=backend))
    stage = simulator._pipeline._filming_stage
    calls: list[str] = []
    monkeypatch.setattr(stage, 'auto_exposure', lambda image: calls.append('auto_exposure') or image)

    with cancellable(lambda: True), pytest.raises(SimulationCancelled):
        simulator.process(_image())

    assert calls == []


@pytest.mark.parametrize('backend', _BACKENDS)
def test_checking_for_a_request_does_not_change_the_result(backend: str) -> None:
    image = _image()
    expected = Simulator(_params(backend=backend)).process(image)

    with cancellable(lambda: False):
        result = Simulator(_params(backend=backend)).process(image)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('backend', _BACKENDS)
def test_a_stopped_simulator_gives_the_same_result_when_run_again(backend: str) -> None:
    image = _image()
    simulator = Simulator(_params(backend=backend))
    expected = simulator.process(image)
    count = _StopAfter(None)
    with cancellable(count):
        simulator.process(image)

    for checks_before_stopping in range(count.checks):
        with cancellable(_StopAfter(checks_before_stopping)), pytest.raises(SimulationCancelled):
            simulator.process(image)
        np.testing.assert_array_equal(simulator.process(image), expected)
