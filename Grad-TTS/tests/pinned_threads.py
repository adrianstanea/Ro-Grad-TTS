"""CPU thread counts the pinned float digests in these tests were recorded at (OPEN_QUESTIONS #7, 2026-12-22).

CPU reductions may split their work by the intra-op thread count, so a digest of float outputs reproduces only at the
thread count it was recorded at. Two counts are in use:

- ``RECORDED_THREADS`` = 40: torch's default intra-op count in the ``bogdan/ro-tts-*`` images on staria (dgx-18-04,
  80 logical CPUs; ``torch.get_num_threads()`` prints 40 there), where the D0, G2A/D1A/M1A, S5-unchanged and
  H31-unchanged pins were captured. Observed on 2026-12-22 (umbrella experiments/forks/a6a7-cpu-suites-2026-12.md):
  those pins reproduce at 40 threads and not at 4, at the pre-change and at the A6 + A7 commits alike.
- ``tests/a6_trajectory.py`` ``THREADS`` = 4: the A6 T4 records, captured at the shared-server limit.

Run the suites with ``OMP_NUM_THREADS`` and ``MKL_NUM_THREADS`` unset, so torch starts at its default count (40 on
staria), and leave the T4 driver to lower its own process to 4. Raising the count after start is avoided: in the
Matcha image ``torch.set_num_threads(n)`` for n >= 20 after the model code was imported, then a forward, segfaulted
(observed 2026-12-23 at the pre-change and A6 + A7 commits; n = 4 and 8 did not, and torch's default 40 without the
call did not). So ``cpu_threads`` calls ``torch.set_num_threads`` only when the count differs.

Tests whose pins depend on the count carry ``@pytest.mark.cpu_threads(RECORDED_THREADS)``; ``tests/conftest.py``
sets torch to that count for the test and restores it afterwards, and sets ``OMP_NUM_THREADS`` and
``MKL_NUM_THREADS`` to it meanwhile, so subprocesses the test starts (``make_export`` runs the training script) run at
the same count whatever the outer environment says. Module-scoped fixtures that compute pinned values run under
``cpu_threads(...)`` themselves (a marker applies to the test, not to fixtures set up before it).
"""

import os
from contextlib import contextmanager

RECORDED_THREADS = 40
ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")  # read by the OpenMP and MKL runtimes of subprocesses


@contextmanager
def cpu_threads(n: int):
    """Run the block with torch, and the subprocesses it starts, at ``n`` intra-op CPU threads; then restore the
    previous count and environment."""
    import torch

    prev = torch.get_num_threads()
    env = {k: os.environ.get(k) for k in ENV}
    if prev != n:  # see the module docstring: no set_num_threads call at the count torch already has
        torch.set_num_threads(n)
    os.environ.update({k: str(n) for k in ENV})
    try:
        yield
    finally:
        if torch.get_num_threads() != prev:
            torch.set_num_threads(prev)
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
