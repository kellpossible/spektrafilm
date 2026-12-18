from __future__ import annotations

import os
import signal
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy import QtCore, QtWidgets

from spektrafilm.utils.cancellation import SimulationCancelled, raise_if_cancelled
from spektrafilm_gui import app as app_module
from spektrafilm_gui import controller as controller_module
from spektrafilm_gui import controller_runtime
from spektrafilm_gui import widget_sections
from spektrafilm_gui.controller import GuiController

from .test_controller_output import _SaveScanHarness

pytestmark = pytest.mark.integration


@pytest.fixture(scope='module')
def qt_app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class _FakeButton:
    def __init__(self) -> None:
        self.enabled = True

    def setEnabled(self, enabled: bool) -> None:  # noqa: N802 - Qt API name
        self.enabled = enabled


class _FakeSimulationSection:
    def __init__(self) -> None:
        self.preview_button = _FakeButton()
        self.scan_button = _FakeButton()
        self.save_button = _FakeButton()
        self.scan_cancellable = False

    def set_scan_cancellable(self, cancellable: bool) -> None:
        self.scan_cancellable = cancellable
        if cancellable:
            self.scan_button.setEnabled(True)


def _harness_with_buttons(monkeypatch) -> tuple[_SaveScanHarness, _FakeSimulationSection]:
    harness = _SaveScanHarness(monkeypatch)
    section = _FakeSimulationSection()
    harness.controller._widgets = SimpleNamespace(simulation=section)
    return harness, section


def _worker(execute_request) -> tuple[controller_runtime.SimulationWorker, dict[str, list]]:
    worker = controller_runtime.SimulationWorker(object(), execute_request=execute_request)
    emitted: dict[str, list] = {'finished': [], 'failed': [], 'cancelled': []}
    worker.signals.finished.connect(emitted['finished'].append)
    worker.signals.failed.connect(emitted['failed'].append)
    worker.signals.cancelled.connect(lambda: emitted['cancelled'].append(True))
    return worker, emitted


def test_worker_reports_the_result_of_a_simulation_that_was_left_to_finish(qt_app) -> None:
    worker, emitted = _worker(lambda request: 'result')

    worker.run()

    assert emitted == {'finished': ['result'], 'failed': [], 'cancelled': []}
    assert worker.cancel_requested is False


def test_worker_stops_a_simulation_at_its_next_step(qt_app) -> None:
    steps: list[int] = []

    def execute_request(request):
        for step in range(5):
            raise_if_cancelled()
            steps.append(step)
            if step == 1:
                worker.cancel()
        return 'result'

    worker, emitted = _worker(execute_request)

    worker.run()

    assert steps == [0, 1]
    assert emitted == {'finished': [], 'failed': [], 'cancelled': [True]}
    assert worker.cancel_requested is True


def test_worker_discards_a_result_that_arrives_after_the_request_to_stop(qt_app) -> None:
    def execute_request(request):
        worker.cancel()
        return 'result'

    worker, emitted = _worker(execute_request)

    worker.run()

    assert emitted == {'finished': [], 'failed': [], 'cancelled': [True]}


def test_worker_still_reports_failures(qt_app) -> None:
    def execute_request(request):
        raise ValueError('bad input')

    worker, emitted = _worker(execute_request)

    worker.run()

    assert emitted == {'finished': [], 'failed': ['ValueError: bad input'], 'cancelled': []}


def test_a_request_to_stop_made_for_one_worker_does_not_stop_another(qt_app) -> None:
    first, _ = _worker(lambda request: raise_if_cancelled() or 'first')
    second, emitted = _worker(lambda request: raise_if_cancelled() or 'second')

    first.cancel()
    second.run()

    assert emitted['finished'] == ['second']


def test_scan_button_becomes_cancel_while_a_scan_runs(monkeypatch) -> None:
    harness, section = _harness_with_buttons(monkeypatch)

    harness.controller.run_scan()

    assert section.scan_cancellable is True
    assert (section.preview_button.enabled, section.scan_button.enabled, section.save_button.enabled) == (False, True, False)

    harness.finish_simulation('Scan', 0.6)

    assert section.scan_cancellable is False
    assert (section.preview_button.enabled, section.scan_button.enabled, section.save_button.enabled) == (True, True, True)


def test_scan_button_does_not_become_cancel_for_a_preview(monkeypatch) -> None:
    harness, section = _harness_with_buttons(monkeypatch)

    harness.controller.run_preview()

    assert section.scan_cancellable is False
    assert section.scan_button.enabled is False


def test_pressing_the_button_during_a_scan_asks_it_to_stop(monkeypatch) -> None:
    harness, section = _harness_with_buttons(monkeypatch)
    harness.run_scan(0.6)
    output_before = harness.layer
    harness.started.clear()
    harness.controller.run_scan()
    worker = harness.started[0]
    assert worker.cancel_requested is False

    harness.controller.run_scan()

    # No second scan is started; the running one is told to stop.
    assert len(harness.started) == 1
    assert worker.cancel_requested is True
    assert harness.statuses[-1] == 'Cancelling scan...'
    assert section.scan_button.enabled is False
    assert harness.controller._active_simulation_worker is worker

    harness.controller._on_simulation_cancelled()

    assert harness.statuses[-1] == 'Scan cancelled'
    assert harness.controller._active_simulation_worker is None
    assert harness.layer is output_before
    assert section.scan_cancellable is False
    assert (section.preview_button.enabled, section.scan_button.enabled, section.save_button.enabled) == (True, True, True)


def test_cancel_reports_whether_it_asked_a_simulation_to_stop(monkeypatch) -> None:
    harness, _section = _harness_with_buttons(monkeypatch)
    assert harness.controller.cancel_simulation() is False

    harness.controller.run_preview()
    assert harness.controller.cancel_simulation() is True
    assert harness.statuses[-1] == 'Cancelling preview...'
    # It has been asked already.
    assert harness.controller.cancel_simulation() is False

    harness.controller._on_simulation_cancelled()
    assert harness.statuses[-1] == 'Preview cancelled'
    assert harness.controller.cancel_simulation() is False


def test_cancelling_a_scan_made_for_saving_saves_nothing(monkeypatch) -> None:
    harness, _section = _harness_with_buttons(monkeypatch)
    harness.run_preview(0.5)

    harness.controller.save_output_layer()
    harness.controller.cancel_simulation()
    harness.controller._on_simulation_cancelled()

    assert harness.saves == []
    assert harness.statuses[-1] == 'Scan cancelled, output not saved'
    assert harness.controller._pending_save is None

    # The next scan is an ordinary one.
    harness.run_scan(0.6)
    assert harness.saves == []


def test_a_cancelled_scan_leaves_the_earlier_scan_in_place_and_up_to_date(monkeypatch) -> None:
    harness, _section = _harness_with_buttons(monkeypatch)
    harness.run_scan(0.6)

    harness.controller.run_scan()
    harness.controller.cancel_simulation()
    harness.controller._on_simulation_cancelled()
    harness.started.clear()
    harness.controller.save_output_layer()

    # The scan on screen was made with these settings, so it is saved as it is.
    assert harness.started == []
    np.testing.assert_allclose(harness.saves[0][1], 0.6)


def test_a_scan_cancelled_after_a_setting_changed_does_not_make_the_old_scan_current(monkeypatch) -> None:
    harness, _section = _harness_with_buttons(monkeypatch)
    harness.run_scan(0.6)
    harness.gui_state.simulation.exposure_compensation_ev = 1.5

    harness.controller.run_scan()
    harness.controller.cancel_simulation()
    harness.controller._on_simulation_cancelled()
    harness.started.clear()
    harness.controller.save_output_layer()

    assert [request.mode_label for request in harness.started_requests()] == ['Scan']
    assert harness.saves == []


def test_a_pending_auto_preview_runs_after_a_cancelled_simulation(monkeypatch) -> None:
    harness, _section = _harness_with_buttons(monkeypatch)
    scheduled: list[object] = []
    monkeypatch.setattr(harness.controller, 'request_auto_preview', lambda *args: scheduled.append(True))
    harness.controller.run_scan()
    harness.controller._pending_auto_preview = True

    harness.controller.cancel_simulation()
    harness.controller._on_simulation_cancelled()

    assert scheduled == [True]


def test_a_cancelled_simulation_keeps_the_simulator_and_an_error_drops_it(monkeypatch) -> None:
    controller = GuiController(viewer=object(), widgets=object())
    outcomes: list[Exception | None] = [SimulationCancelled('stop'), RuntimeError('boom')]

    class FakeSimulator:
        def update_params(self, params) -> None:
            pass

        def process(self, image):
            raise outcomes.pop(0)

    simulator = FakeSimulator()
    controller._runtime_simulator = simulator
    controller._next_runtime_digest_applies_stock_specifics = False
    digests: list[bool] = []
    monkeypatch.setattr(
        controller_module,
        'digest_params',
        lambda params, apply_stocks_specifics: digests.append(apply_stocks_specifics) or params,
    )

    with pytest.raises(SimulationCancelled):
        controller._process_image_with_runtime(np.zeros((2, 2, 3)), object())

    # The simulator stays, so the next run does not apply the film stock's specifics again.
    assert controller._runtime_simulator is simulator
    with pytest.raises(RuntimeError):
        controller._process_image_with_runtime(np.zeros((2, 2, 3)), object())
    assert controller._runtime_simulator is None
    assert digests == [False, False]


def test_simulation_section_shows_cancel_on_the_scan_button(qt_app) -> None:
    section = widget_sections.SimulationSection()
    assert section.scan_button.text() == 'SCAN'
    scan_tooltip = section.scan_button.toolTip()
    section.scan_button.setEnabled(False)

    section.set_scan_cancellable(True)

    assert section.scan_button.text() == 'CANCEL'
    assert section.scan_button.isEnabled()
    assert 'Stop the scan' in section.scan_button.toolTip()

    section.set_scan_cancellable(False)

    assert section.scan_button.text() == 'SCAN'
    assert section.scan_button.toolTip() == scan_tooltip


def test_clicking_the_scan_button_asks_the_controller_to_scan_or_cancel(qt_app, monkeypatch) -> None:
    harness = _SaveScanHarness(monkeypatch)
    section = widget_sections.SimulationSection()
    harness.controller._widgets = SimpleNamespace(simulation=section)
    section.scan_requested.connect(harness.controller.run_scan)

    section.scan_button.click()
    assert section.scan_button.text() == 'CANCEL'
    assert len(harness.started) == 1

    section.scan_button.click()
    assert harness.started[0].cancel_requested is True
    assert not section.scan_button.isEnabled()

    harness.controller._on_simulation_cancelled()
    assert section.scan_button.text() == 'SCAN'
    assert section.scan_button.isEnabled()


@pytest.fixture
def restore_interrupt_handler():
    handler = signal.getsignal(signal.SIGINT)
    yield
    signal.signal(signal.SIGINT, handler)


def test_interrupt_stops_a_running_simulation_instead_of_quitting(restore_interrupt_handler) -> None:
    quits: list[int] = []
    signal.signal(signal.SIGINT, lambda signum, frame: quits.append(signum))
    running = [True]
    controller = SimpleNamespace(cancel_simulation=lambda: running.pop() if running else False)

    app_module.install_interrupt_handler(controller)
    signal.raise_signal(signal.SIGINT)
    assert quits == []

    # Nothing is left to stop: the interrupt quits as before.
    signal.raise_signal(signal.SIGINT)
    assert quits == [signal.SIGINT]


def test_interrupt_without_a_python_handler_in_place_is_not_passed_on(restore_interrupt_handler) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    controller = SimpleNamespace(cancel_simulation=lambda: False)

    app_module.install_interrupt_handler(controller)

    signal.raise_signal(signal.SIGINT)


# Importing napari raises deprecation warnings of its dependencies.
@pytest.mark.filterwarnings('ignore::DeprecationWarning')
def test_ctrl_c_through_napari_cancels_a_scan_and_then_quits(qt_app, monkeypatch, restore_interrupt_handler) -> None:
    """Send real interrupts to an event loop set up as ``napari.run`` does."""
    from napari._qt.utils import _maybe_allow_interrupt

    harness = _SaveScanHarness(monkeypatch)
    section = widget_sections.SimulationSection()
    harness.controller._widgets = SimpleNamespace(simulation=section)
    events: list[str] = []
    monkeypatch.setattr(
        controller_module,
        'set_status',
        lambda viewer, message, timeout_ms=5000: events.append(message),
    )

    def slow_simulation(request):
        # A scan that only ends when it is asked to stop.
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            raise_if_cancelled()
            time.sleep(0.005)
        raise RuntimeError('the scan was never asked to stop')

    monkeypatch.setattr(harness.controller, '_execute_simulation_request', slow_simulation)
    pool = QtCore.QThreadPool()
    monkeypatch.setattr(harness.controller, '_thread_pool', pool)

    def interrupt() -> None:
        os.kill(os.getpid(), signal.SIGINT)

    def interrupt_when_idle() -> None:
        if harness.controller._active_simulation_worker is None:
            events.append('idle: second interrupt')
            interrupt()
        else:
            QtCore.QTimer.singleShot(10, interrupt_when_idle)

    def start() -> None:
        app_module.install_interrupt_handler(harness.controller)
        harness.controller.run_scan()
        QtCore.QTimer.singleShot(100, interrupt)
        QtCore.QTimer.singleShot(150, interrupt_when_idle)

    watchdog = QtCore.QTimer()
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(lambda: (events.append('watchdog'), qt_app.exit()))
    watchdog.start(15000)
    QtCore.QTimer.singleShot(0, start)

    # After the loop ends napari passes the interrupt that ended it to Python's own handler.
    with pytest.raises(KeyboardInterrupt):
        with _maybe_allow_interrupt(qt_app):
            qt_app.exec_()
    watchdog.stop()
    pool.waitForDone(5000)

    assert events == ['Computing scan...', 'Cancelling scan...', 'Scan cancelled', 'idle: second interrupt']
    assert harness.errors == []
    assert harness.controller._active_simulation_worker is None
