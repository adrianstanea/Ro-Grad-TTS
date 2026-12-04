"""R3 porting gate (ADR 0017 item 3), pre-registered before the engine port was run.

CRITERION (fixed in advance; do not loosen without the orchestrator's approval):
on identical initial weights, identical batches and identical seeds, the engine path
(train_engine.py: ro_tts_train.Engine + GradTTSAdapter) must reproduce the verified reference loop
(train_round1.py) BIT FOR BIT for 3 consecutive optimizer steps, in fp32:

- the initial weights and every batch (x, x_lengths, y, y_lengths, stress) are identical;
- the three losses (dur, prior, diff) are identical at every step;
- every gradient tensor before clipping is identical, and so is each clipped group's norm
  (encoder, then decoder, max_norm 1);
- every gradient tensor after clipping (what Adam sees) is identical;
- every parameter after each optimizer step is identical.

"Identical" means ``torch.equal`` (same dtype, shape and bits); no tolerance. Two comparisons:

1. engine with ``reseed_every_step=False`` against the unmodified reference (one seed at start);
2. engine with ``reseed_every_step=True`` (the production default) against the reference with the
   same per-step reseed injected at the start of each step (tests/gate_capture.py ``--reseed``).

On CPU this runs for every Round arm. On the GPU (deterministic mode, fp32) the same comparison
runs when CUDA is present (``RO_TTS_GATE_GPU=1``). Negative controls prove the comparison can fail:
a 10% learning-rate change, and the production engine against the reference without the injected
reseed, must both be detected.

Speaker arms (added with contract/exit-codes, research/26 §3.1): S2 (round2_s2) is R1-spk plus factorised
stress ids, so it now has the 16-speaker embedding of round1_spk. The reference loop has no speaker input
(``GradTTS(..., n_spks=1, spk_emb_dim=None, ...)``, no ``speaker_ids``, no ``spk`` in its step; params.py has
no speaker setting), so it can't run round2_s2 (or round1_spk, never in this gate before) as it is. For the speaker
arms the unchanged reference runs with the speaker map injected by tests/gate_capture.py (``install_speakers``:
the training manifest's map, the upstream speaker embedding, the dataset's ids, each batch's ``spk`` passed to
``compute_loss``), and the batch record includes ``spk``. The criterion is the same (bitwise, both comparisons).
Here the manifest is the first 10 validation rows (3 speakers), so ``n_spks = 3``. A further negative control
proves the speaker ids reach the comparison: the reference with every utterance given the next speaker's id
must differ from step 1 on.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
pytestmark = pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
STEPS = 3
ARMS = ["round1", "round1_marks", "round2_s2", "round1_spk"]  # the last two: speaker map injected (see above)
GPU = os.environ.get("RO_TTS_GATE_GPU") == "1"


@pytest.fixture(scope="module")
def manifests(tmp_path_factory):
    d = tmp_path_factory.mktemp("manifests")
    rows = VAL.read_text(encoding="utf-8").splitlines()[:10]
    (d / "train.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return d


def capture(path, arm, manifests, tmp_path, *extra):
    run_dir = tmp_path / f"{path}-{len(list(tmp_path.iterdir()))}"
    out = run_dir.with_suffix(".pt")
    cmd = [
        sys.executable,
        str(HERE / "tests" / "gate_capture.py"),
        path,
        "--arm",
        arm,
        "--manifests",
        str(manifests),
        "--run-dir",
        str(run_dir),
        "--out",
        str(out),
        "--steps",
        str(STEPS),
        *extra,
    ]
    if GPU:
        cmd.append("--deterministic")
    env = os.environ.copy()
    env.pop("MLFLOW_TRACKING_URI", None)
    if not GPU:
        env["CUDA_VISIBLE_DEVICES"] = ""  # the CPU gate stays on the CPU in a GPU container too
    res = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True, timeout=1800)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-4000:]
    rec = torch.load(out, weights_only=True)
    assert rec["device"] == ("cuda" if GPU else "cpu")
    spk = [b[5] for b in rec["batch"]]  # the speaker ids reached compute_loss exactly for the speaker arms
    assert all((s is not None) == (arm in ("round2_s2", "round1_spk")) for s in spk), arm
    return rec


def differences(a, b):
    """Every compared quantity that is not bit-identical (empty list = gate passes)."""
    diffs = []

    def same(x, y, what):
        if (x is None) != (y is None) or (x is not None and not torch.equal(x, y)):
            diffs.append(what)

    for key in ("loss", "batch", "pre_clip", "norm", "post_clip", "param"):
        if len(a[key]) != len(b[key]):
            diffs.append(f"{key}: {len(a[key])} vs {len(b[key])} records")
    assert a["init"].keys() == b["init"].keys()
    for k in a["init"]:
        same(a["init"][k], b["init"][k], f"init {k}")
    for i, (x, y) in enumerate(zip(a["loss"], b["loss"], strict=False)):
        same(x, y, f"loss step {i + 1}")
    for i, (x, y) in enumerate(zip(a["norm"], b["norm"], strict=False)):
        same(x, y, f"grad norm call {i + 1}")
    for key in ("batch", "pre_clip", "post_clip", "param"):
        for i, (xs, ys) in enumerate(zip(a[key], b[key], strict=False)):
            if len(xs) != len(ys):
                diffs.append(f"{key} {i}: {len(xs)} vs {len(ys)} tensors")
            for j, (x, y) in enumerate(zip(xs, ys, strict=False)):
                same(x, y, f"{key} record {i + 1} tensor {j}")
    return diffs


def check_complete(rec):
    """Guard against a vacuous pass: 3 steps, two clip groups per step, real gradients."""
    assert len(rec["loss"]) == STEPS and len(rec["param"]) == STEPS and len(rec["post_clip"]) == STEPS
    assert len(rec["norm"]) == 2 * STEPS and len(rec["pre_clip"]) == 2 * STEPS
    assert all(torch.isfinite(loss).all() for loss in rec["loss"])
    grads = [g for g in rec["post_clip"][0] if g is not None]
    assert len(grads) > 100 and any(g.abs().sum() > 0 for g in grads)


@pytest.mark.parametrize("arm", ARMS)
def test_engine_matches_reference_bitwise(arm, manifests, tmp_path):
    ref = capture("reference", arm, manifests, tmp_path)
    eng = capture("engine", arm, manifests, tmp_path, "engine.reseed_every_step=false")
    check_complete(ref)
    assert differences(ref, eng) == []


@pytest.mark.parametrize("arm", ARMS)
def test_production_engine_matches_reseeded_reference_bitwise(arm, manifests, tmp_path):
    ref = capture("reference", arm, manifests, tmp_path, "--reseed")
    eng = capture("engine", arm, manifests, tmp_path, "engine.reseed_every_step=true")
    check_complete(ref)
    assert differences(ref, eng) == []


def test_negative_controls_are_detected(manifests, tmp_path):
    ref = capture("reference", "round2_s2", manifests, tmp_path)
    lr = capture("engine", "round2_s2", manifests, tmp_path, "engine.reseed_every_step=false", "optim.lr=1.1e-4")
    d = differences(ref, lr)
    assert d and not any(
        x.startswith(("init", "batch", "loss step 1", "pre_clip record 1 ", "grad norm call 1")) for x in d
    ), d  # step 1 is identical; the update and everything after differ
    assert "param record 1 tensor 0" in d
    reseeded = capture("engine", "round2_s2", manifests, tmp_path, "engine.reseed_every_step=true")
    assert "loss step 1" in differences(ref, reseeded)
    shifted = capture("reference", "round2_s2", manifests, tmp_path, "--shift-speakers")
    d = differences(ref, shifted)  # ref equals the engine (test above), so this is what the gate would see
    assert "batch record 1 tensor 5" in d and "loss step 1" in d, d  # same weights and data, other speaker ids
    assert not any(x.startswith("init") for x in d), d
