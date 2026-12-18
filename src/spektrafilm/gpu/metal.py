"""Minimal Metal compute runtime: device, kernels, and float32 image buffers.

Only available on macOS with ``pyobjc-framework-Metal`` installed. Everything
here is plumbing; the image operations built on top live in
:mod:`spektrafilm.gpu.ops`.
"""

from __future__ import annotations

import contextlib
import importlib.resources
import sys
import threading
from collections import defaultdict

import numpy as np

SHADER_FILES = (
    'common.metal',
    'pointwise.metal',
    'blur.metal',
    'resize.metal',
    'lut.metal',
    'noise.metal',
)

_PARAMS_INDEX = 0
_COMMAND_BUFFER_COMPLETED = 4


class MetalUnavailableError(RuntimeError):
    """Raised when Metal compute cannot be used on this machine."""


class MetalExecutionError(RuntimeError):
    """Raised when the GPU reports a failure while running kernels."""


def _import_metal():
    if sys.platform != 'darwin':
        raise MetalUnavailableError('Metal is only available on macOS')
    try:
        import Metal  # pylint: disable=import-outside-toplevel
        import objc  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise MetalUnavailableError(
            'the pyobjc-framework-Metal package is not installed'
        ) from exc
    return Metal, objc


def load_shader_source() -> str:
    package = importlib.resources.files('spektrafilm.gpu') / 'shaders'
    return '\n'.join((package / name).read_text(encoding='utf-8') for name in SHADER_FILES)


class GpuImage:
    """An H x W x 3 float32 image stored in a Metal buffer.

    Images are treated as immutable by the operations in
    :mod:`spektrafilm.gpu.ops`. The buffer goes back to the context's pool
    when the image is garbage collected.
    """

    __slots__ = ('_context', 'buffer', 'height', 'width')

    def __init__(self, context: 'MetalContext', buffer, height: int, width: int):
        self._context = context
        self.buffer = buffer
        self.height = int(height)
        self.width = int(width)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.height, self.width, 3)

    @property
    def nbytes(self) -> int:
        return self.height * self.width * 3 * 4

    def view(self) -> np.ndarray:
        """Numpy view of the buffer memory, only valid while this image is alive.

        The GPU must be idle (see :meth:`MetalContext.flush`) before reading.
        """
        memory = self.buffer.contents().as_buffer(self.nbytes)
        return np.frombuffer(memory, dtype=np.float32).reshape(self.shape)

    def to_numpy(self, dtype=np.float64) -> np.ndarray:
        """Copy the image out of GPU memory, waiting for pending kernels."""
        self._context.flush()
        return np.array(self.view(), dtype=dtype)

    def __del__(self):
        context, buffer = self._context, self.buffer
        self._context = None
        self.buffer = None
        if context is not None and buffer is not None:
            context.recycle(buffer)


class MetalContext:
    """Owns the Metal device, the compiled kernels and a pool of image buffers."""

    def __init__(self):
        metal, objc = _import_metal()
        self._metal = metal
        self._objc = objc
        device = metal.MTLCreateSystemDefaultDevice()
        if device is None:
            raise MetalUnavailableError('no Metal device was found')
        self._device = device
        self._queue = device.newCommandQueue()
        self._library = self._compile(load_shader_source())
        self._pipelines: dict[str, object] = {}
        self._pool: dict[int, list] = defaultdict(list)
        self._pooling = False
        self._pending = None
        self._lock = threading.RLock()

    @property
    def device_name(self) -> str:
        return str(self._device.name())

    # setup

    def _compile(self, source: str):
        metal = self._metal
        options = metal.MTLCompileOptions.alloc().init()
        # Fast math lets the compiler assume no NaN/inf and reorder arithmetic,
        # which costs accuracy against the float64 CPU pipeline.
        if hasattr(options, 'setMathMode_') and hasattr(metal, 'MTLMathModeSafe'):
            options.setMathMode_(metal.MTLMathModeSafe)
        else:
            options.setFastMathEnabled_(False)
        library, error = self._device.newLibraryWithSource_options_error_(source, options, None)
        if library is None:
            raise MetalUnavailableError(f'Metal shader compilation failed: {error}')
        return library

    def _pipeline(self, name: str):
        pipeline = self._pipelines.get(name)
        if pipeline is None:
            function = self._library.newFunctionWithName_(name)
            if function is None:
                raise KeyError(f'unknown Metal kernel: {name}')
            pipeline, error = self._device.newComputePipelineStateWithFunction_error_(function, None)
            if pipeline is None:
                raise MetalUnavailableError(f'could not build Metal kernel {name}: {error}')
            self._pipelines[name] = pipeline
        return pipeline

    # sessions

    @contextlib.contextmanager
    def session(self):
        """Scope for a batch of GPU work.

        Serialises access to the device, provides the autorelease pool that
        Metal objects need on worker threads, and frees pooled image buffers
        when the outermost session ends.
        """
        with self._lock:
            outermost = not self._pooling
            self._pooling = True
            try:
                with self._objc.autorelease_pool():
                    try:
                        yield self
                    finally:
                        self.flush(raise_errors=sys.exc_info()[0] is None)
            finally:
                if outermost:
                    self._pooling = False
                    self._pool.clear()

    # buffers

    def _new_buffer(self, nbytes: int):
        buffer = self._device.newBufferWithLength_options_(
            max(int(nbytes), 4), self._metal.MTLResourceStorageModeShared
        )
        if buffer is None:
            raise MetalExecutionError(f'could not allocate a {nbytes} byte Metal buffer')
        return buffer

    def recycle(self, buffer) -> None:
        with self._lock:
            if self._pooling:
                self._pool[int(buffer.length())].append(buffer)

    def empty(self, height: int, width: int) -> GpuImage:
        """Uninitialised image of the given size."""
        nbytes = max(int(height) * int(width) * 12, 4)
        with self._lock:
            pooled = self._pool.get(nbytes)
            buffer = pooled.pop() if pooled else self._new_buffer(nbytes)
        return GpuImage(self, buffer, height, width)

    def upload(self, array) -> GpuImage:
        """Copy an H x W x 3 array into a new GPU image."""
        array = np.asarray(array)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(f'expected an H x W x 3 image, got shape {array.shape}')
        # the buffer may come from the pool while queued kernels still read it
        self.flush()
        image = self.empty(array.shape[0], array.shape[1])
        if array.size:
            np.copyto(image.view(), array, casting='unsafe')
        return image

    def as_image(self, value) -> GpuImage:
        return value if isinstance(value, GpuImage) else self.upload(value)

    def table(self, array, dtype=np.float32):
        """Small constant buffer (curves, LUTs, kernel weights), float32 unless told otherwise."""
        data = np.ascontiguousarray(array, dtype=dtype)
        if data.size == 0:
            data = np.zeros(1, dtype=dtype)
        raw = data.tobytes()
        buffer = self._device.newBufferWithBytes_length_options_(
            raw, len(raw), self._metal.MTLResourceStorageModeShared
        )
        if buffer is None:
            raise MetalExecutionError('could not allocate a Metal table buffer')
        return buffer

    # execution

    def run(self, kernel: str, width: int, height: int, params: bytes, buffers) -> None:
        """Queue one kernel over a width x height grid.

        ``buffers`` are bound in order starting at index 1; ``params`` is the
        packed parameter struct bound at index 0. Entries may be
        :class:`GpuImage` instances or raw Metal buffers. Kernels run in the
        order they are queued, so a buffer can safely be reused by a later
        kernel once the image that owned it is gone.
        """
        if width <= 0 or height <= 0:
            return
        metal = self._metal
        pipeline = self._pipeline(kernel)
        with self._lock:
            if self._pending is None:
                self._pending = self._queue.commandBuffer()
            encoder = self._pending.computeCommandEncoder()
            encoder.setComputePipelineState_(pipeline)
            encoder.setBytes_length_atIndex_(params, len(params), _PARAMS_INDEX)
            for index, entry in enumerate(buffers, start=1):
                raw = entry.buffer if isinstance(entry, GpuImage) else entry
                encoder.setBuffer_offset_atIndex_(raw, 0, index)
            group_width = int(pipeline.threadExecutionWidth())
            group_height = max(int(pipeline.maxTotalThreadsPerThreadgroup()) // group_width, 1)
            encoder.dispatchThreads_threadsPerThreadgroup_(
                metal.MTLSizeMake(int(width), int(height), 1),
                metal.MTLSizeMake(group_width, group_height, 1),
            )
            encoder.endEncoding()

    def flush(self, *, raise_errors: bool = True) -> None:
        """Run all queued kernels and wait for them to finish."""
        with self._lock:
            pending, self._pending = self._pending, None
            if pending is None:
                return
            pending.commit()
            pending.waitUntilCompleted()
            status, error = pending.status(), pending.error()
            if raise_errors and status != _COMMAND_BUFFER_COMPLETED:
                raise MetalExecutionError(f'Metal command buffer failed: {error}')


_CONTEXT: MetalContext | None = None
_CONTEXT_ERROR: MetalUnavailableError | None = None
_CONTEXT_LOCK = threading.Lock()


def get_context() -> MetalContext:
    """Process-wide Metal context, created (and its shaders compiled) on first use."""
    global _CONTEXT, _CONTEXT_ERROR  # pylint: disable=global-statement
    with _CONTEXT_LOCK:
        if _CONTEXT is not None:
            return _CONTEXT
        if _CONTEXT_ERROR is not None:
            raise _CONTEXT_ERROR
        try:
            _CONTEXT = MetalContext()
        except MetalUnavailableError as exc:
            _CONTEXT_ERROR = exc
            raise
        return _CONTEXT


def metal_unavailable_reason() -> str | None:
    """Why Metal compute cannot be used here, or ``None`` when it can."""
    try:
        get_context()
    except MetalUnavailableError as exc:
        return str(exc)
    return None


def metal_available() -> bool:
    return metal_unavailable_reason() is None
