"""Cooperative cancellation of a running simulation.

A simulation cannot be interrupted from outside while it computes, so it stops
itself: the code that runs it names a function that says whether to stop, and
the pipeline calls ``raise_if_cancelled`` between its steps::

    with cancellable(stop_requested.is_set):
        scan = simulator.process(image)

``SimulationCancelled`` is raised from ``process`` once the function returns
true. The function is looked up per thread, so a simulation in one thread is
not stopped by a request made for another.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_should_cancel: ContextVar[Callable[[], bool] | None] = ContextVar('spektrafilm_should_cancel', default=None)


class SimulationCancelled(Exception):
    """Raised inside a simulation that was asked to stop."""


@contextmanager
def cancellable(should_cancel: Callable[[], bool]) -> Iterator[None]:
    """Let simulations run in this block be stopped when ``should_cancel()`` is true."""
    token = _should_cancel.set(should_cancel)
    try:
        yield
    finally:
        _should_cancel.reset(token)


def raise_if_cancelled() -> None:
    """Stop here if the simulation running in this thread was asked to stop."""
    should_cancel = _should_cancel.get()
    if should_cancel is not None and should_cancel():
        raise SimulationCancelled('The simulation was cancelled.')


__all__ = ['SimulationCancelled', 'cancellable', 'raise_if_cancelled']
