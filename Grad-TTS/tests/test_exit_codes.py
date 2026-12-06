"""research/30 audit CR3: train_engine exits non-zero unless the run finished, so the queue never treats a capped
or stopped base run as done (and never starts its --after stages).

Both non-zero codes are checked end to end through ``python train_engine.py``: exit 4 (stop_after_step) and exit 3
(GPU budget, audit nit N3). The engine counts no GPU-seconds on CPU, so the budget run accounts wall time as one
GPU, the same way as ``ro_tts_train``'s ``one_gpu`` test fixture, and caps it so the first step uses it up.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
# train_engine lives in the fork root and test_backend next to this file; put both on the path before either is
# imported, so this module also runs on its own (audit nit N4: it used to rely on another test module's insert)
sys.path[:0] = [str(HERE), str(Path(__file__).resolve().parent)]

from ro_tts_train import read_status  # noqa: E402
from test_backend import TINY, VAL, _val_rows, _write  # noqa: E402
from train_engine import EXIT_CODES, exit_code  # noqa: E402

# Run train_engine.py as __main__ with GPU-time accounting on CPU (Engine._n_gpus -> 1); argv after -c is passed on
BUDGET_RUNNER = (
    "import runpy, sys\n"
    "from ro_tts_train.engine import Engine\n"
    "Engine._n_gpus = lambda self: 1\n"
    "sys.argv = ['train_engine.py', *sys.argv[1:]]\n"
    "runpy.run_path('train_engine.py', run_name='__main__')\n"
)


def test_exit_code_mapping():
    assert (exit_code("finished"), exit_code("budget"), exit_code("stopped")) == (0, 3, 4)
    assert set(EXIT_CODES) == {"finished", "budget", "stopped"}  # every Engine.fit() result
    with pytest.raises(KeyError):
        exit_code("failed")  # failures raise inside fit(); they never return


def _overrides(tmp_path, *extra):
    rows = _val_rows()[:4]
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    _write(manifests / "train.jsonl", rows)
    _write(manifests / "val.jsonl", rows)
    return [
        "experiment=round1", "seed=3", f"data.manifest_dir={manifests}", *TINY,
        "engine.batch_size=2", "engine.max_steps=4", "engine.save_every=4", "engine.log_every=1",
        "engine.num_workers=0", f"engine.run_dir={tmp_path / 'run'}", "engine.deterministic=false", "compile=eager",
        *extra,
    ]  # fmt: skip


def _run(cmd):
    env = dict(os.environ)
    env.pop("MLFLOW_TRACKING_URI", None)
    return subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True, timeout=1800)


@pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
def test_stopped_run_exits_4(tmp_path):
    res = _run([sys.executable, "train_engine.py", *_overrides(tmp_path, "engine.stop_after_step=2")])
    assert res.returncode == 4, res.stdout[-2000:] + res.stderr[-3000:]


@pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
def test_budget_run_exits_3(tmp_path):
    res = _run([sys.executable, "-c", BUDGET_RUNNER, *_overrides(tmp_path, "engine.max_gpu_hours=1e-9")])
    assert res.returncode == 3, res.stdout[-2000:] + res.stderr[-3000:]
    status = read_status(tmp_path / "run")
    assert (status.state, status.reason, status.step) == ("stopped", "budget", 1)  # capped after one step, not done
