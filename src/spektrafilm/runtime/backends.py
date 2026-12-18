"""Compute backends of the simulation pipeline.

A backend provides the three stage classes and the glue the pipeline needs to
run them: a session scope around each processed image and a way to turn the
stage output back into a numpy array.
"""

from __future__ import annotations

import contextlib
import warnings
from dataclasses import dataclass
from typing import Callable, ContextManager

import numpy as np

from spektrafilm.runtime.services.resize import ResizingService
from spektrafilm.runtime.stages import FilmingStage, PrintingStage, ScanningStage

COMPUTE_BACKENDS = ("cpu", "metal")


@dataclass(frozen=True)
class ComputeBackend:
    name: str
    filming_stage: type
    printing_stage: type
    scanning_stage: type
    resizing_service: type
    session: Callable[[], ContextManager]
    to_numpy: Callable[[object], np.ndarray | None]


def _identity(image):
    return image


CPU_BACKEND = ComputeBackend(
    name="cpu",
    filming_stage=FilmingStage,
    printing_stage=PrintingStage,
    scanning_stage=ScanningStage,
    resizing_service=ResizingService,
    session=contextlib.nullcontext,
    to_numpy=_identity,
)


def _metal_backend() -> ComputeBackend:
    from spektrafilm.gpu.metal import GpuImage, get_context  # pylint: disable=import-outside-toplevel
    from spektrafilm.gpu.stages import (  # pylint: disable=import-outside-toplevel
        MetalFilmingStage,
        MetalPrintingStage,
        MetalResizingService,
        MetalScanningStage,
    )

    context = get_context()

    def to_numpy(image):
        if isinstance(image, GpuImage):
            return image.to_numpy(np.float64)
        return image

    return ComputeBackend(
        name="metal",
        filming_stage=MetalFilmingStage,
        printing_stage=MetalPrintingStage,
        scanning_stage=MetalScanningStage,
        resizing_service=MetalResizingService,
        session=context.session,
        to_numpy=to_numpy,
    )


def metal_unavailable_reason() -> str | None:
    """Why the Metal backend cannot be used on this machine, or None when it can."""
    from spektrafilm.gpu.metal import metal_unavailable_reason as reason  # pylint: disable=import-outside-toplevel

    return reason()


def resolve_compute_backend(name: str) -> ComputeBackend:
    """Backend for a ``settings.compute_backend`` value.

    'metal' falls back to the CPU backend, with a warning, on machines where
    Metal compute is not available, so the same settings work everywhere.
    """
    if name == "cpu":
        return CPU_BACKEND
    if name == "metal":
        reason = metal_unavailable_reason()
        if reason is None:
            return _metal_backend()
        warnings.warn(
            f"The Metal compute backend is not available ({reason}); using the CPU instead.",
            RuntimeWarning,
            stacklevel=2,
        )
        return CPU_BACKEND
    raise ValueError(f"Unknown compute backend {name!r}, expected one of {COMPUTE_BACKENDS}")


__all__ = [
    "COMPUTE_BACKENDS",
    "ComputeBackend",
    "CPU_BACKEND",
    "metal_unavailable_reason",
    "resolve_compute_backend",
]
