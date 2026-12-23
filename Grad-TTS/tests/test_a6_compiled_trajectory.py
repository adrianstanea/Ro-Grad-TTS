"""Compiled-encoder trajectory, next to A6 T4 (OPEN_QUESTIONS #7, 2026-12-23), Grad-TTS.

Why: the V100 A/A of the A6 + A7 head against Round 1 differed from the first logged step, while the eager T4
(tests/test_a6_trajectory.py) stayed green. The real runs compile ``encoder`` and ``decoder.estimator`` with inductor
(configs/compile/inductor.yaml); T4 runs ``compile=eager``. On the CPU, the S5 commit 0aa52db's
``DurationPredictor`` input check made dynamo break the compiled encoder's graph (text_encoder.py, ``logw =
self.proj_w(...)`` and the check's ``raise``), which changes the compiled graphs' dropout random draws, and A7 (d)
(f0e2e79, the attention map not kept) changed the compiled values from step 2; neither changes an eager value.

CRITERIA (fixed before the fix, with the records captured at the Round 1 fork commit 3e4cf75):

- ``ARM`` (round1_spk, the A/A arm), trained by ``tests/a6_trajectory.py --compile-encoder --steps 3`` in a fresh
  process: T4's engine path and settings (CPU, fp32, deterministic, seed 1, 4 threads, the 64-row Round 1 val manifest
  as the train set) with ``compile=eager`` replaced by ``engine.compile_targets=[encoder]`` (inductor on the encoder,
  the target CPU inductor compiles; CPU inductor cannot compile ``decoder.estimator``) and only the final export, gives
  records equal to tests/a6_fixtures/t4c_compiled_encoder_3e4cf75.json: the initial ``state_dict`` sha256, per step the
  batch ids' sha256, the batch size, the ``metrics.jsonl`` train row (``float.hex``) and the ``state_dict`` sha256
  after it, the step-3 export's digests, and dynamo's ``unique_graphs`` and ``calls_captured`` counts (a graph break
  in the compiled encoder adds graphs: 3e4cf75 compiles 3 graphs over the 3 steps, 0aa52db 6). Exact equality; a
  failure names the first step that differs.
- Expected: red at 282948d (more graphs; step 1 differs), green after the fix (a Python-bool DP check, A7 (d)
  reverted). Like T4, the records are CPU- and image-specific (``bogdan/ro-tts-gradtts``) and skip when the manifests
  are not mounted.

Capture (at 3e4cf75 only, with this driver copied into that tree): ``python tests/test_a6_compiled_trajectory.py
<out.json>`` in the Grad-TTS container.
"""

import json
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))

from a6_trajectory import VAL  # noqa: E402
from test_a6_trajectory import first_difference, run  # noqa: E402

RECORDS = TESTS / "a6_fixtures" / "t4c_compiled_encoder_3e4cf75.json"
ARM = "round1_spk"
STEPS = 3
EXTRA = ("--compile-encoder", "--steps", str(STEPS))

mounted = pytest.mark.skipif(not VAL.is_file(), reason=f"{VAL} not mounted")


def pinned() -> dict:
    return json.loads(RECORDS.read_text(encoding="utf-8"))


def test_t4c_records_are_complete():
    rec = pinned()
    assert set(rec) == {"init", "steps", "val", "exports", "dynamo"}
    assert [s["row"]["step"] for s in rec["steps"]] == list(range(1, STEPS + 1))
    assert all(set(s) == {"batch", "n", "params", "row"} for s in rec["steps"])
    assert [e["step"] for e in rec["exports"]] == [STEPS]
    assert rec["val"] == {} and set(rec["dynamo"]) == {"calls_captured", "unique_graphs"}
    params = [rec["init"], *(s["params"] for s in rec["steps"])]
    assert len(set(params)) == len(params)


@mounted
def test_t4c_compiled_encoder_trajectory_pinned(tmp_path):
    got = run(ARM, tmp_path / ARM, tmp_path / f"{ARM}.json", *EXTRA)
    assert got["dynamo"] == pinned()["dynamo"], f"dynamo graph counts {got['dynamo']} != {pinned()['dynamo']}"
    diff = first_difference(got, pinned())
    assert diff is None, diff


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(prefix="a6t4c-") as d:
        captured = run(ARM, Path(d) / ARM, Path(d) / f"{ARM}.json", *EXTRA)
    Path(sys.argv[1]).write_text(json.dumps(captured, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"captured {ARM}: {len(captured['steps'])} steps, dynamo {captured['dynamo']}")
