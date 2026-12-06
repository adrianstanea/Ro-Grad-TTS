"""G2 P-gate (part 1), ADR 0013 A0-A3 for round3_g2 through the engine (docs/collab/contract/G2-brief.md §6 P0-P5,
modelled on tests/test_engine_resume_s5.py and the Matcha D1 tests/test_engine_resume_d1.py). The same file is the
CPU check and the V100 gate.

CRITERIA (fixed before these tests were run):

- Data: as tests/test_engine_resume_spk.py, the first real Round 1 validation row of each of 10 speakers (10 rows,
  batch 2 -> 5 batches per epoch), ``model.n_spks=10``; ``val.jsonl`` holds the same rows.
- A0/A1, A/A: two uninterrupted 8-step round3_g2 runs match bit for bit in every logged value and in the final model,
  optimizer, scheduler, scaler, step, sampler, adapter and RNG state. Every row logs ``cfm_loss`` (finite), none logs
  ``diff`` or ``diff_loss``; the resolved config records ``model.objective`` {cfm, 1e-4}; the checkpoint's adapter
  state records ``arm: round3_g2``; the decoder moved from its init.
- A2/A3, resume: runs stopped after step 3 (mid-epoch) and step 5 (epoch boundary), then resumed, match control A bit
  for bit in all of these; ``decoder.estimator.final_conv.weight`` (the velocity head) is named explicitly.

Device from the environment, as tests/test_engine_resume_s5.py: ``GRADTTS_TEST_DEVICE=cuda`` is the V100 gate, fp32
with ``compile=inductor`` and ``engine.deterministic=true`` (train.yaml's training setting); the default ``cpu``
hides the GPUs from the runs and keeps ``compile=eager`` with ``engine.deterministic=false``, as the other engine
resume tests. ``segments.json`` proves the device (1 GPU per segment on cuda, 0 on CPU).
"""

import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest
import torch

from ro_tts_train import read_status

HERE = Path(__file__).resolve().parents[1]
VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
DEVICE = os.environ.get("GRADTTS_TEST_DEVICE", "cpu")
pytestmark = [
    pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted"),
    pytest.mark.skipif(DEVICE == "cuda" and not torch.cuda.is_available(), reason="needs a GPU"),
]
assert DEVICE in ("cpu", "cuda"), DEVICE
STEPS = 8
SEED = 3
N_TRAIN_SPK = 10
VOLATILE = ("time", "elapsed")  # wall clock differs by design
TRAINING_STATE = ("model", "optimizer", "schedulers", "scaler", "step", "sampler", "adapter", "rng")
HEAD = "decoder.estimator.final_conv.weight"  # the velocity field's last layer
HW = {
    "cpu": ["compile=eager", "engine.deterministic=false"],
    "cuda": ["compile=inductor", "engine.deterministic=true"],  # the V100 training setting (fp32 + compile)
}[DEVICE]


def _write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture(scope="module")
def manifests(tmp_path_factory):
    by_spk = defaultdict(list)
    for line in VAL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_spk[row["speaker"]].append(row)
    speakers = sorted(by_spk)
    assert len(speakers) > N_TRAIN_SPK
    d = tmp_path_factory.mktemp("g2_manifests")
    train = [by_spk[s][0] for s in speakers[1 : N_TRAIN_SPK + 1]]
    _write(d / "train.jsonl", train)
    _write(d / "val.jsonl", train)
    return d


def _run(manifests, run_dir, *overrides):
    env = os.environ.copy()
    env.pop("MLFLOW_TRACKING_URI", None)
    if DEVICE == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""  # a CPU run even where a GPU is visible
    cmd = [
        sys.executable,
        "train_engine.py",
        "experiment=round3_g2",
        f"seed={SEED}",
        f"data.manifest_dir={manifests}",
        f"model.n_spks={N_TRAIN_SPK}",
        "engine.batch_size=2",
        f"engine.max_steps={STEPS}",
        "engine.save_every=4",
        "engine.log_every=1",
        "engine.num_workers=2",
        f"engine.run_dir={run_dir}",
        *HW,
        *overrides,
    ]
    res = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True, timeout=3600)
    # research/30 CR3 (exit-codes pin): a stop_after_step stop exits 4 ("stopped"), a finished run 0
    stopped = any(o.startswith("engine.stop_after_step=") and o != "engine.stop_after_step=0" for o in overrides)
    assert res.returncode == (4 if stopped else 0), res.stdout[-2000:] + res.stderr[-4000:]
    return res


def _rows(run_dir):
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    return [{k: v for k, v in r.items() if k not in VOLATILE} for r in rows]


def _final(run_dir, step=STEPS):
    man = json.loads((run_dir / "checkpoints" / "manifest.json").read_text())
    last = man["generations"][-1]
    assert last["step"] == step
    return torch.load(run_dir / "checkpoints" / last["file"], map_location="cpu", weights_only=True)


def _same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same, a, b))
    return a == b


def _gpus_per_segment(run_dir):
    return {s["n_gpus"] for s in json.loads((run_dir / "segments.json").read_text())}


@pytest.fixture(scope="module")
def controls(manifests, tmp_path_factory):
    dirs = [tmp_path_factory.mktemp(name) / "run" for name in ("g2_control_a", "g2_control_b")]
    for d in dirs:
        _run(manifests, d)
    return dirs


def test_aa_controls_match_bitwise(controls):
    sys.path.insert(0, str(HERE))
    from accelerate.utils import set_seed
    from gradtts_ro.adapter import GradTTSAdapter
    from gradtts_ro.backend import SPEAKER_STATE_KEYS
    from gradtts_ro.config import TrainConfig

    from ro_tts_data.speakers import SpeakerMap

    a, b = controls
    rows = _rows(a)
    assert [r["step"] for r in rows] == list(range(1, STEPS + 1))
    assert {"loss", "dur", "prior", "cfm_loss", "grad_norm/encoder", "grad_norm/decoder", "lr"} <= rows[0].keys()
    assert not any(k in r for r in rows for k in ("diff", "diff_loss"))
    assert all(math.isfinite(r["cfm_loss"]) for r in rows)
    assert rows == _rows(b)
    fa, fb = _final(a), _final(b)
    for k in TRAINING_STATE:
        assert _same(fa[k], fb[k]), k
    assert read_status(a).state == "finished" and _gpus_per_segment(a) == {int(DEVICE == "cuda")}
    raw = json.loads((a / "config.json").read_text())
    assert raw["arm"] == "round3_g2" and raw["model"]["objective"] == {"name": "cfm", "sigma_min": 1e-4}
    assert bool(raw["engine"]["compile_targets"]) == (DEVICE == "cuda")
    assert len(raw["speaker_map"]["speakers"]) == N_TRAIN_SPK
    assert fa["adapter"]["arm"] == "round3_g2"
    c = TrainConfig.model_validate({k: v for k, v in raw.items() if k not in SPEAKER_STATE_KEYS})
    with torch.random.fork_rng(devices=[]):
        set_seed(c.seed)  # as the engine builds
        init = GradTTSAdapter(c, SpeakerMap.from_checkpoint(fa)).build_model().state_dict()
    assert not torch.equal(fa["model"][HEAD].cpu(), init[HEAD])  # the decoder trained


@pytest.mark.parametrize("stop_at", [3, 5], ids=["mid-epoch", "epoch-boundary"])
def test_resume_matches_uninterrupted(manifests, controls, tmp_path, stop_at):
    run_dir = tmp_path / "run"
    first = _run(manifests, run_dir, f"engine.stop_after_step={stop_at}")
    assert "stopped at step" in first.stdout and read_status(run_dir).state == "stopped"
    assert max(r["step"] for r in _rows(run_dir)) == stop_at
    second = _run(manifests, run_dir)
    assert f"resumed step-{stop_at:09d}.pt at step {stop_at}" in second.stdout
    assert read_status(run_dir).state == "finished" and _gpus_per_segment(run_dir) == {int(DEVICE == "cuda")}
    assert _rows(run_dir) == _rows(controls[0])
    ref, new = _final(controls[0]), _final(run_dir)
    assert torch.equal(new["model"][HEAD].cpu(), ref["model"][HEAD].cpu())  # also in the whole state_dict below
    for k in TRAINING_STATE:
        assert _same(new[k], ref[k]), k
