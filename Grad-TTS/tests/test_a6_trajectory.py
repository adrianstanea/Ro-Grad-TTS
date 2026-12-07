"""A6 T4, per-arm model trajectories (umbrella docs/collab/contract/A6-brief.md §3 T4), Grad-TTS.

CRITERIA (fixed before the records were captured, and before the loader is changed):

- Coverage: every registered engine experiment (``gradtts_ro.config.ARMS``, the 6 of tests/test_a6_manifests.py) is
  either in ``ARMS`` or in ``NOT_COVERED`` with its reason, never both; and the fixture holds exactly ``ARMS`` plus one
  adaptation
  (``round1`` + ``adapt=bas_10``, ``engine.init_from`` = the round1 T4 run's final export).
- Each arm, trained by tests/a6_trajectory.py in a fresh process (the engine path of ``python train_engine.py``: CPU,
  fp32, deterministic, ``compile=eager``, seed 1, the real 64-row Round 1 val manifest as the train set
  (``data.train_split=val``), the config's batch size and ``num_workers``, ``STEPS`` = 5 steps, an ``export_steps``
  export at step 3 and the final one at 5), gives records equal to the ones captured at the pre-change commit (fork
  main 103aa72) in the ``bogdan/ro-tts-gradtts`` image (tests/a6_fixtures/t4_trajectory_103aa72.json): the initial
  ``state_dict`` sha256; per step the sha256 of the batch's utterance ids, the batch size, the ``metrics.jsonl`` train
  row (loss terms, grad norms, lr, epoch) bitwise (``float.hex``) and the ``state_dict`` sha256 after the step; per
  export the sha256 of its weights and of the whole export in canonical form (tests/a6_trajectory.py). Grad-TTS has no
  validation hook, so there are no ``val/*`` rows. Every field compares by exact equality; a failure names the first
  step that differs and its fields.
- The records are CPU- and image-specific (like tests/test_default_arms_unchanged.py): run this in the image they were
  captured in. They skip when the manifests are not mounted.

Arm inputs come from ``/store`` (read-only): the A4′ sidecar for S2 and S5 (tests/a6_trajectory.py). Only digests and
floats are committed.

Capture (at the pre-change commit only): ``python tests/test_a6_trajectory.py <out.json>`` in the arm's container.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent  # Grad-TTS/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS))
os.environ.pop("GRADTTS_ARM", None)

from a6_trajectory import ADAPTATION, ARM_INPUTS, VAL  # noqa: E402

RECORDS = TESTS / "a6_fixtures" / "t4_trajectory_103aa72.json"
ARMS = tuple(ARM_INPUTS)
ADAPT_KEY = f"{ADAPTATION[0]}/adapt_{ADAPTATION[1]}"
ADAPT_DIR = "adapt"  # run roots are <work>/<arm> and <work>/adapt in the capture and the test alike
NOT_COVERED: dict[str, str] = {}  # every Grad-TTS arm is covered

mounted = pytest.mark.skipif(not VAL.is_file(), reason=f"{VAL} not mounted")


def registered_arms() -> list[str]:
    """As tests/test_a6_manifests.py: ``gradtts_ro.config.ARMS``, which are also the experiment configs."""
    from gradtts_ro.config import ARMS as REGISTERED

    assert sorted(REGISTERED) == sorted(p.stem for p in (ROOT / "configs" / "experiment").glob("*.yaml"))
    return list(REGISTERED)


def run(arm: str, run_root: Path, out: Path, *extra: str) -> dict:
    cmd = [sys.executable, str(TESTS / "a6_trajectory.py"), arm, str(run_root), str(out), *extra]
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])}
    env.pop("MLFLOW_TRACKING_URI", None)
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=7200, check=False)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-6000:]
    return json.loads(out.read_text(encoding="utf-8"))


def base_export(run_root: Path) -> Path:
    (path,) = run_root.glob("*/seed-*/exports/step-000000005.pt")
    return path


def capture_all(work: Path) -> dict:
    """Every arm, then the adaptation from the round1 run's final export."""
    out = {}
    for arm in ARMS:
        out[arm] = run(arm, work / arm, work / f"{arm}.json")
    base, adapt = ADAPTATION
    extra = ["--adapt", adapt, "--init-from", str(base_export(work / base))]
    out[ADAPT_KEY] = run(base, work / ADAPT_DIR, work / "adapt.json", *extra)
    return out


def first_difference(got: dict, pinned: dict) -> str | None:
    """None when equal, else where the records first differ (the step and its fields; no values)."""
    if got.keys() != pinned.keys():
        return f"record keys {sorted(got)} != {sorted(pinned)}"
    if got["init"] != pinned["init"]:
        return "init: state_dict before step 1"
    n = max(len(got["steps"]), len(pinned["steps"]))
    for k in range(n):
        a = got["steps"][k] if k < len(got["steps"]) else {}
        b = pinned["steps"][k] if k < len(pinned["steps"]) else {}
        fields = sorted(f for f in a.keys() | b.keys() if a.get(f) != b.get(f))
        val = str(k + 1)
        if got["val"].get(val) != pinned["val"].get(val):
            fields.append("val")
        if fields:
            return f"step {k + 1}: {', '.join(fields)}"
    if got["val"] != pinned["val"]:
        return f"val rows at steps {sorted(got['val'])} != {sorted(pinned['val'])}"
    for a, b in zip(got["exports"], pinned["exports"], strict=False):
        fields = sorted(f for f in a.keys() | b.keys() if a.get(f) != b.get(f))
        if fields:
            return f"export at step {b.get('step')}: {', '.join(fields)}"
    if len(got["exports"]) != len(pinned["exports"]):
        return f"{len(got['exports'])} exports != {len(pinned['exports'])}"
    return None


def pinned() -> dict:
    return json.loads(RECORDS.read_text(encoding="utf-8"))


_RECORDS: dict[str, dict] = {}


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("a6t4")


def records(arm: str, work: Path) -> dict:
    if arm not in _RECORDS:
        _RECORDS[arm] = run(arm, work / arm, work / f"{arm}.json")
    return _RECORDS[arm]


def test_t4_every_registered_arm_is_covered_or_listed():
    registered = registered_arms()
    assert len(registered) == 6
    assert set(ARMS) | set(NOT_COVERED) == set(registered)
    assert not set(ARMS) & set(NOT_COVERED)
    assert set(pinned()) == {*ARMS, ADAPT_KEY}


def test_t4_records_are_complete():
    """The fixture pins what the criteria name: 5 steps and both exports (no validation hook: no val rows)."""
    for key, rec in pinned().items():
        assert len(rec["steps"]) == 5, key
        assert all(set(s) == {"batch", "n", "params", "row"} for s in rec["steps"]), key
        assert all(s["row"]["step"] == k for k, s in enumerate(rec["steps"], 1)), key
        assert rec["val"] == {}, key
        assert [e["step"] for e in rec["exports"]] == [3, 5], key
        # every step trained (the weights moved) and on a new batch within an epoch
        params = [rec["init"], *(s["params"] for s in rec["steps"])]
        assert len(set(params)) == len(params), key


@mounted
@pytest.mark.parametrize("arm", ARMS)
def test_t4_trajectory_pinned(arm, work):
    assert first_difference(records(arm, work), pinned()[arm]) is None, first_difference(records(arm, work), pinned()[arm])


@mounted
def test_t4_adaptation_pinned(work):
    base, adapt = ADAPTATION
    records(base, work)
    extra = ["--adapt", adapt, "--init-from", str(base_export(work / base))]
    got = run(base, work / ADAPT_DIR, work / "adapt.json", *extra)
    diff = first_difference(got, pinned()[ADAPT_KEY])
    assert diff is None, diff


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(prefix="a6t4-") as d:
        captured = capture_all(Path(d))
    Path(sys.argv[1]).write_text(json.dumps(captured, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"captured {len(captured)} records")
