"""S5 gate P4 (part 1), ADR 0013 A0-A3 for round2_s5 through the engine (docs/collab/contract/S5-G1-brief.md: "A0-A3
resume bitwise for S5 on V100 (Grad-TTS fp32 + compile ...)"). The same file is the CPU check and the V100 gate.

CRITERIA (fixed before these tests were run):

- Data: as tests/test_engine_resume_spk.py, real Round 1 validation rows of 10 speakers (10 rows, batch 2 -> 5
  batches per epoch), ``model.n_spks=10``; ``val.jsonl`` holds the same rows. Each speaker's row is the first whose
  sentence no earlier speaker read (SWARA's speakers read the same texts). A synthetic A4′ sidecar
  (``ro_tts_frontend.testing``, as tests/test_s5.py) labels them; its RoLEX covers only the words of the first 5
  rows, so the others' new words are OOV and carry the unknown stress id 3 (research/26 A15 b).
- A/A: two uninterrupted 8-step runs match bit for bit in every logged value and in the final model, optimizer,
  scheduler, scaler, step, sampler, adapter and RNG state. The DP's new weights trained: the embedding's rows 0
  (unstressed), 1 (primary) and 3 (unknown) moved from their init (``dp_stress_seed(3)``), ``conv_1_extra`` is
  nonzero.
- Resume: runs stopped after step 3 (mid-epoch) and step 5 (epoch boundary), then resumed, match control A bit for
  bit in all of these; ``encoder.dp_stress_emb.weight`` and ``encoder.proj_w.conv_1_extra`` are named explicitly.

Device from the environment, as Matcha's ``MATCHA_TEST_DEVICE``: ``GRADTTS_TEST_DEVICE=cuda`` is the V100 gate, fp32
with ``compile=inductor`` and ``engine.deterministic=true`` (train.yaml's training setting, research/30 C4); the
default ``cpu`` hides the GPUs from the runs and keeps ``compile=eager`` with ``engine.deterministic=false``, as the
other engine resume tests (CPU kernels are deterministic anyway). ``segments.json`` proves the device (1 GPU per
segment on cuda, 0 on CPU).
"""

import hashlib
import json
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
DP_KEYS = ("encoder.dp_stress_emb.weight", "encoder.proj_w.conv_1_extra")  # S5's new weights
HW = {
    "cpu": ["compile=eager", "engine.deterministic=false"],
    "cuda": ["compile=inductor", "engine.deterministic=true"],  # the V100 training setting (fp32 + compile)
}[DEVICE]


def _write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture(scope="module")
def manifests(tmp_path_factory):
    from ro_tts_frontend.stress_labels import read_stress_sidecar
    from ro_tts_frontend.testing import first_vowel_rolex, write_test_sidecar

    by_spk = defaultdict(list)
    for line in VAL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_spk[row["speaker"]].append(row)
    speakers = sorted(by_spk)
    assert len(speakers) > N_TRAIN_SPK
    d = tmp_path_factory.mktemp("s5_manifests")
    # one row of each of 10 speakers, each a different sentence (SWARA's speakers read the same texts: their first
    # rows are one sentence, which would leave no OOV word)
    train, seen = [], set()
    for s in speakers[1 : N_TRAIN_SPK + 1]:
        train.append(next(r for r in by_spk[s] if r["text"] not in seen))
        seen.add(train[-1]["text"])
    _write(d / "train.jsonl", train)
    _write(d / "val.jsonl", train)
    # RoLEX of the first 5 rows only: words new in the others are OOV -> stress id 3 (A15 b)
    lex = first_vowel_rolex([r["text"] for r in train[:5]], d / "rolex")
    write_test_sidecar(train, d / "stress_labels.jsonl", lex)
    words = [w for r in read_stress_sidecar(d / "stress_labels.jsonl")[1] for w in r.words]
    assert any(w.reason == "oov" for w in words) and any(w.reason != "oov" for w in words)
    return d


def _labels(manifests):
    path = manifests / "stress_labels.jsonl"
    return f"data.stress_labels={{sidecar:'{path}',sha256:'{hashlib.sha256(path.read_bytes()).hexdigest()}'}}"


def _run(manifests, run_dir, *overrides):
    env = os.environ.copy()
    env.pop("MLFLOW_TRACKING_URI", None)
    if DEVICE == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""  # a CPU run even where a GPU is visible
    cmd = [
        sys.executable,
        "train_engine.py",
        "experiment=round2_s5",
        f"seed={SEED}",
        f"data.manifest_dir={manifests}",
        _labels(manifests),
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
    dirs = [tmp_path_factory.mktemp(name) / "run" for name in ("s5_control_a", "s5_control_b")]
    for d in dirs:
        _run(manifests, d)
    return dirs


def test_aa_controls_match_bitwise(controls):
    sys.path.insert(0, str(HERE))
    from gradtts_ro.adapter import dp_stress_seed

    a, b = controls
    rows = _rows(a)
    assert [r["step"] for r in rows] == list(range(1, STEPS + 1))
    assert {"loss", "dur", "prior", "diff", "grad_norm/encoder", "grad_norm/decoder", "lr"} <= rows[0].keys()
    assert rows == _rows(b)
    fa, fb = _final(a), _final(b)
    for k in TRAINING_STATE:
        assert _same(fa[k], fb[k]), k
    assert read_status(a).state == "finished" and _gpus_per_segment(a) == {int(DEVICE == "cuda")}
    cfg = json.loads((a / "config.json").read_text())
    assert cfg["arm"] == "round2_s5" and cfg["model"]["n_stress"] == 0
    assert cfg["model"]["dp_stress"] == {"n": 4, "dim": 64}
    assert bool(cfg["engine"]["compile_targets"]) == (DEVICE == "cuda")
    assert len(cfg["speaker_map"]["speakers"]) == N_TRAIN_SPK
    emb, extra = fa["model"]["encoder.dp_stress_emb.weight"], fa["model"]["encoder.proj_w.conv_1_extra"]
    init = torch.randn(4, 64, generator=torch.Generator().manual_seed(dp_stress_seed(SEED)))
    moved = (emb != init).any(dim=1).tolist()
    assert moved[0] and moved[1] and moved[3], moved  # unstressed, primary and the unknown id were trained on
    assert extra.any()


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
    for k in DP_KEYS:  # the S5 weights by name (also covered by the whole state_dict below)
        assert torch.equal(new["model"][k].cpu(), ref["model"][k].cpu()), k
    for k in TRAINING_STATE:
        assert _same(new[k], ref[k]), k
