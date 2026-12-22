"""CPU thread counts the pinned float digests in these tests were recorded at (OPEN_QUESTIONS #7, 2026-12-22).

CPU reductions may split their work by the intra-op thread count, so a digest of float outputs reproduces only at the
thread count it was recorded at. Two counts are in use:

- ``RECORDED_THREADS`` = 40: torch's default intra-op count in the ``bogdan/ro-tts-*`` images on staria (dgx-18-04,
  80 logical CPUs; ``torch.get_num_threads()`` prints 40 there), where the D0, G2A/D1A/M1A, S5-unchanged and
  H31-unchanged pins were captured. Observed on 2026-12-22 (umbrella experiments/forks/a6a7-cpu-suites-2026-12.md):
  those pins reproduce at 40 threads and not at 4, at the pre-change and at the A6 + A7 commits alike.
- ``tests/a6_trajectory.py`` ``THREADS`` = 4: the A6 T4 records, captured at the shared-server limit.

Tests whose pins depend on the count carry ``@pytest.mark.cpu_threads(RECORDED_THREADS)``; ``tests/conftest.py``
sets torch to that count for the test and restores it afterwards. Module-scoped fixtures that compute pinned values
run under ``cpu_threads(...)`` themselves (a marker applies to the test, not to fixtures set up before it).
"""

from contextlib import contextmanager

RECORDED_THREADS = 40


@contextmanager
def cpu_threads(n: int):
    """Run the block with torch at ``n`` intra-op CPU threads, then restore the previous count."""
    import torch

    prev = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(prev)
