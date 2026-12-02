"""ADR 0013 resume checks for train_round1.py on CPU (A0-A3, mid-epoch and epoch-boundary).

A 10-utterance subset with batch size 2 gives 5 batches per epoch, so stopping after step 3 is
mid-epoch and after step 5 is the epoch boundary. Two uninterrupted A/A controls must match each
other bit for bit; each resumed run must then match them bit for bit in every logged loss and in
the final weights. Two DataLoader workers exercise prefetching.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
pytestmark = pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
STEPS = 8


@pytest.fixture(scope="module")
def manifests(tmp_path_factory):
    d = tmp_path_factory.mktemp("manifests")
    rows = VAL.read_text(encoding="utf-8").splitlines()[:10]
    for name in ("train.jsonl", "val.jsonl"):
        (d / name).write_text("\n".join(rows) + "\n", encoding="utf-8")
    return d


def _run(manifests, run_dir, *extra, extra_env=None):
    env = os.environ | {"GRADTTS_ARM": "round2_s2", "ROUND1_MANIFESTS": str(manifests)} | (extra_env or {})
    if not extra_env:
        env.pop("MLFLOW_TRACKING_URI", None)
    cmd = [sys.executable, "train_round1.py", "--seed", "3", "--batch-size", "2", "--max-steps", str(STEPS),
           "--save-every", "4", "--log-every", "1", "--num-workers", "2", "--run-dir", str(run_dir), *extra]
    res = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True, timeout=1800)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-4000:]
    return res


def _losses(run_dir):
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    return [{k: v for k, v in r.items() if k != "time"} for r in rows]  # wall-clock differs by design


def _final_model(run_dir):
    man = json.loads((run_dir / "checkpoints" / "manifest.json").read_text())
    last = man["generations"][-1]
    assert last["step"] == STEPS
    return torch.load(run_dir / "checkpoints" / last["file"], weights_only=True)["model"]


def _same_weights(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture(scope="module")
def controls(manifests, tmp_path_factory):
    dirs = [tmp_path_factory.mktemp(name) / "run" for name in ("control_a", "control_b")]
    for d in dirs:
        _run(manifests, d)
    return dirs


def test_aa_controls_match_bitwise(controls):
    a, b = controls
    assert _losses(a) == _losses(b)
    assert _same_weights(_final_model(a), _final_model(b))
    assert json.loads((a / "status.json").read_text())["state"] == "finished"


@pytest.mark.parametrize("stop_at", [3, 5], ids=["mid-epoch", "epoch-boundary"])
def test_resume_matches_uninterrupted(manifests, controls, tmp_path, stop_at):
    run_dir = tmp_path / "run"
    first = _run(manifests, run_dir, "--stop-after-step", str(stop_at))
    assert "stopped at step" in first.stdout
    assert json.loads((run_dir / "status.json").read_text())["state"] == "stopped"
    second = _run(manifests, run_dir)
    assert f"resumed step-{stop_at:09d}.pt at step {stop_at}" in second.stdout
    assert _losses(run_dir) == _losses(controls[0])
    assert _same_weights(_final_model(run_dir), _final_model(controls[0]))


def test_resume_refuses_changed_identity(manifests, controls, tmp_path):
    run_dir = tmp_path / "run"
    _run(manifests, run_dir, "--stop-after-step", "2")
    env = os.environ | {"GRADTTS_ARM": "round2_s2", "ROUND1_MANIFESTS": str(manifests)}
    env.pop("MLFLOW_TRACKING_URI", None)  # launchers set it; this test is about identity, not tracking
    res = subprocess.run([sys.executable, "train_round1.py", "--seed", "3", "--batch-size", "4", "--max-steps", "8",
                          "--num-workers", "0", "--run-dir", str(run_dir)],
                         cwd=HERE, env=env, capture_output=True, text=True, timeout=600)
    assert res.returncode != 0 and "run identity changed" in res.stderr


def test_mlflow_one_run_across_resume(manifests, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")  # file store for tests only
    uri = f"file://{tmp_path / 'mlruns'}"
    run_dir = tmp_path / "run"
    _run(manifests, run_dir, "--stop-after-step", "3", extra_env={"MLFLOW_TRACKING_URI": uri, "MLFLOW_ALLOW_FILE_STORE": "true"})
    run_id = json.loads((run_dir / "run.json").read_text())["mlflow_run_id"]
    _run(manifests, run_dir, extra_env={"MLFLOW_TRACKING_URI": uri, "MLFLOW_ALLOW_FILE_STORE": "true"})
    assert json.loads((run_dir / "run.json").read_text())["mlflow_run_id"] == run_id
    man = json.loads((run_dir / "checkpoints" / "manifest.json").read_text())
    ckpt = torch.load(run_dir / "checkpoints" / man["generations"][-1]["file"], weights_only=True)
    assert ckpt["identity"]["mlflow_run_id"] == run_id
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED" and run.data.tags["arm"] == "round2_s2"
    exp = client.get_experiment(run.info.experiment_id)
    assert exp.name == "round2-gradtts" and run.info.run_name == "gradtts-round2_s2-seed3"
    assert [m.step for m in client.get_metric_history(run_id, "train/dur")] == list(range(1, STEPS + 1))
    assert len(client.search_runs([run.info.experiment_id])) == 1
