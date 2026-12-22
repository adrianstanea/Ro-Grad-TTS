"""Shared pytest configuration for the Grad-TTS fork's tests."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: a slow test (the full suite runs it; deselect with -m 'not slow')")
    config.addinivalue_line(
        "markers", "cpu_threads(n): run with torch at n CPU threads, the count its pinned digests were recorded at"
    )


@pytest.fixture(autouse=True)
def _pinned_cpu_threads(request):
    """``@pytest.mark.cpu_threads(n)`` (tests/pinned_threads.py): torch at ``n`` threads for this test only."""
    marker = request.node.get_closest_marker("cpu_threads")
    if marker is None:
        yield
        return
    from pinned_threads import cpu_threads

    with cpu_threads(marker.args[0]):
        yield
