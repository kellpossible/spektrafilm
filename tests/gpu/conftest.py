"""Shared setup for the Metal backend tests.

The CPU implementation is the reference ("oracle") throughout: every test
either compares a Metal kernel with the CPU function it mirrors, or the whole
Metal pipeline with the CPU pipeline. All tests are skipped on machines
without Metal compute.
"""

from __future__ import annotations

import pytest

from spektrafilm.runtime.backends import metal_unavailable_reason


@pytest.fixture(scope="session")
def metal():
    """The process-wide Metal context; skips the test when Metal is unavailable."""
    reason = metal_unavailable_reason()
    if reason is not None:
        pytest.skip(f"Metal compute backend unavailable: {reason}")
    from spektrafilm.gpu.metal import get_context

    return get_context()
