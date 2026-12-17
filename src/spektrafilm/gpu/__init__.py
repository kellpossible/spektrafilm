"""Optional GPU compute backend built on Metal (macOS)."""

from spektrafilm.gpu.metal import (
    MetalExecutionError,
    MetalUnavailableError,
    metal_available,
    metal_unavailable_reason,
)

__all__ = [
    'MetalExecutionError',
    'MetalUnavailableError',
    'metal_available',
    'metal_unavailable_reason',
]
