"""research/30 audit CR3: train_engine exits non-zero unless the run finished, so the queue never treats a capped
or stopped base run as done (and never starts its --after stages)."""

import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))  # sibling test module (test_backend)

from train_engine import EXIT_CODES, exit_code  # noqa: E402
from test_backend import N_SPK, TINY, VAL, _val_rows, _write  # noqa: F401


def test_exit_code_mapping():
    assert (exit_code("finished"), exit_code("budget"), exit_code("stopped")) == (0, 3, 4)
    assert set(EXIT_CODES) == {"finished", "budget", "stopped"}  # every Engine.fit() result
    with pytest.raises(KeyError):
        exit_code("failed")  # failures raise inside fit(); they never return


@pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
def test_stopped_run_exits_4(tmp_path):
    rows = _val_rows()[:4]
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    _write(manifests / "train.jsonl", rows)
    _write(manifests / "val.jsonl", rows)
    cmd = [
        sys.executable, "train_engine.py", "experiment=round1", "seed=3", f"data.manifest_dir={manifests}", *TINY,
        "engine.batch_size=2", "engine.max_steps=4", "engine.save_every=4", "engine.log_every=1",
        "engine.num_workers=0", f"engine.run_dir={tmp_path / 'run'}", "engine.deterministic=false", "compile=eager",
        "engine.stop_after_step=2",
    ]  # fmt: skip
    env = dict(os.environ)
    env.pop("MLFLOW_TRACKING_URI", None)
    res = subprocess.run(
        cmd, cwd=os.path.dirname(os.path.dirname(__file__)), env=env, capture_output=True, text=True, timeout=1800
    )
    assert res.returncode == 4, res.stdout[-2000:] + res.stderr[-3000:]
