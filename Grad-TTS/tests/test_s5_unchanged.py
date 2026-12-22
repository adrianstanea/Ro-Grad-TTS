"""S5 gate P0, "every existing arm is unchanged" (docs/collab/contract/S5-G1-brief.md; research/35 §2).

CRITERIA (fixed in this file before the S5 code was run; the expected values were computed from the S5 **base**, the
A4′ fork commit Ro-Grad-TTS ``3e4cf75`` (launch pin c8b4017 plus A4′: round2_s2 = R1-spk plus 4 stress ids,
research/26 §3.1 and A15 b), in ``bogdan/ro-tts-gradtts:latest`` on staria, CPU, by running this file as a script
there; it imports nothing that the base lacks. The first version of this file pinned the launch pin 3b593a3; S5 was
rebased onto the A4′ commit, so the base moved with it):

- For every existing arm (round1, round1_marks, round2_s2 with a sidecar config and a 16-speaker map, round1_spk with
  a 16-speaker map),
  after ``accelerate.utils.set_seed(1)`` the model the adapter builds has the same ``state_dict`` (names, order,
  dtypes, shapes, bytes), and the global CPU RNG is in the same state afterwards (no extra draws).
- The resolved config (``TrainConfig.model_dump(mode="json")`` plus the speaker state, which ``train_engine`` writes
  to run_dir/config.json, MLflow and every export's ``config``) and ``identity_config()`` (plus the speaker state, as
  ``train_engine`` hashes it) are the same JSON, byte for byte (sha256 of the sorted-key dump).
- Step 0 of round1_spk (full size, train mode, a fixed ragged batch of 3, torch and Python seeds 5 before the
  forward): the three losses, every parameter gradient after ``backward`` of their sum, and the torch RNG state
  afterwards are the same bytes.
- R1-spk inference (P5, "an R1-spk export is unaffected"): a tiny R1-spk export trained by the engine (the
  ``make_export`` of tests/test_backend.py, round1 manifest rows) has the same weights, and ``GradTTSBackend``
  gives the same mel for a fixed item and seed, byte for byte.

The existing fingerprint, porting-gate and resume tests are kept with their assertions unchanged as well.

    python tests/test_s5_unchanged.py   # prints the values of the current code
"""

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
from pinned_threads import RECORDED_THREADS  # noqa: E402
os.environ.pop("GRADTTS_ARM", None)

import train_engine  # noqa: E402
from gradtts_ro.adapter import GradTTSAdapter  # noqa: E402

SEED = 1
SPEAKERS = tuple(f"s{i:02d}" for i in range(16))
ARMS = ("round1", "round1_marks", "round2_s2", "round1_spk")
SPEAKER_ARMS = ("round1_spk", "round2_s2")  # research/26 §3.1: S2 is R1-spk plus stress ids
# computed at the A4′ base 3e4cf75 in bogdan/ro-tts-gradtts:latest (8d419e24a935), CPU, 2026-12-05 (module docstring)
EXPECTED = {
    "state": {
        "round1": "b4423929a396f040ae6ad6b7807f3d366a6f500db0c6f46b50db2ccedd3e5038",
        "round1_marks": "b4423929a396f040ae6ad6b7807f3d366a6f500db0c6f46b50db2ccedd3e5038",
        "round2_s2": "408c7e33e41888bfe73ee500140daee2ee7ebf1fc9d098fe49e8cfc1c5ef8a07",
        "round1_spk": "ecdec13d6aab0900037be3bf82357e7eb61b3f63e8a286841a3825d0fcb239bb"
    },
    "rng": {
        "round1": "01cf20f72533b7fc0503f37597cd28e07d258c6175b30bd6ba4d5f0c5cbc9175",
        "round1_marks": "01cf20f72533b7fc0503f37597cd28e07d258c6175b30bd6ba4d5f0c5cbc9175",
        "round2_s2": "204b3a26cb8a6a68a71668c1e81fb1ebf0f3022f993733362fc04d5388a8b7d7",
        "round1_spk": "3b4bc2cc1cc78bd1a69b384df463bfffd50025d0bb852ed67d46883e1eff35c2"
    },
    "config": {
        "round1": "81edb50852f3cce064d6cb83cef0234daf3b930d9ca459de5585180d0ce8e063",
        "round1_marks": "c1e100b5d6db2208d5d919d784ea24322937c0172b10ca130a927891c7173f1a",
        "round2_s2": "b76eb0d8438c7564d6443899f9f69ba9599592e381c55a2cc6e576594233ec0d",
        "round1_spk": "87e4c9cbc2fd143892484ceffe82c710b24db77dec35fe38e3a3198070ed0587"
    },
    "identity": {
        "round1": "88ec1e1458fdbdd9408b85e1aa1e04c9c5f7d17a552e0d3644381359b7a699eb",
        "round1_marks": "021967db1c35556dec8bc434de246b50f51c8118199501604cf0847803aa0ed9",
        "round2_s2": "bfaf23052ded23521a9a4108a2b5b34dd3d5e80c0c7099990ca6327807818923",
        "round1_spk": "a9e80a5862ec50d1caac452aab24bedf1df140c31682ecfe421364de93e802e8"
    },
    "step0_round1_spk": "b96a60c54718042207fc0777606e49ce22759f34ad0e2ebc0a92999dd4947612",
    "r1spk_inference": {
        "weights": "43abfcd1f60e5d1143514a4fc7cf73dd871fea0498bcd52999b68ed66aa70fdd",
        "mel": "6a75ae63c98952b0ab9f512b7ddf35131c0ba433205e222c4774fda9f19bd0af"
    }
}
# A4 and A15: round2_s2 must name its A4′ sidecar; the model is built without reading it
S2_LABELS = {"round2_s2": ["data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"]}
VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
needs_manifest = pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")


def _sha(chunks) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c)
    return h.hexdigest()


def fingerprint(named) -> str:
    def chunks():
        for name, value in named:
            yield f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode()
            yield value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()

    return _sha(chunks())


def json_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def speakers_for(arm: str):
    if arm not in SPEAKER_ARMS:
        return None
    from ro_tts_data.speakers import SpeakerMap

    return SpeakerMap.build(SPEAKERS, n_spks=16, val_speakers=SPEAKERS[:3])


def build(arm: str):
    from accelerate.utils import set_seed

    cfg = train_engine.load_config([f"experiment={arm}", f"seed={SEED}", *S2_LABELS.get(arm, [])])
    speakers = speakers_for(arm)
    set_seed(cfg.seed)
    model = GradTTSAdapter(cfg, speakers).build_model()
    return cfg, speakers, model, torch.get_rng_state()


def observe(arm: str) -> dict:
    cfg, speakers, model, rng = build(arm)
    spk_state = speakers.state() if speakers else {}
    return {
        "state": fingerprint(model.state_dict().items()),
        "rng": hashlib.sha256(rng.numpy().tobytes()).hexdigest(),
        "config": json_sha(cfg.model_dump(mode="json") | spk_state),
        "identity": json_sha(cfg.identity_config() | spk_state),
    }


def ragged_batch() -> dict:
    """A fixed ragged batch of 3 as the collate pads it (x zero-padded, y padded to a multiple of 4)."""
    g = torch.Generator().manual_seed(7)
    x_lengths, y_lengths = torch.tensor([11, 7, 9]), torch.tensor([200, 120, 180])
    x = torch.randint(1, 179, (3, 11), generator=g)
    y = 2.0 * torch.randn(3, 80, 200, generator=g)
    for i in range(3):
        x[i, x_lengths[i] :] = 0
        y[i, :, y_lengths[i] :] = 0.0
    return {"x": x, "x_lengths": x_lengths, "y": y, "y_lengths": y_lengths, "spk": torch.tensor([0, 5, 15])}


def step0(model, batch: dict, **extra) -> dict:
    """Train-mode losses, every gradient and the torch RNG state after one forward + backward (seeds 5)."""
    model.train()
    torch.manual_seed(5)
    random.seed(5)  # the decoder crop offsets (random.choice)
    dur, prior, diff = model.compute_loss(
        batch["x"], batch["x_lengths"], batch["y"], batch["y_lengths"], spk=batch["spk"], out_size=172, **extra
    )
    (dur + prior + diff).backward()
    return {
        "losses": [dur.detach(), prior.detach(), diff.detach()],
        "grads": dict(sorted((n, p.grad) for n, p in model.named_parameters() if p.grad is not None)),
        "rng": torch.get_rng_state(),
    }


def step0_sha(obs: dict) -> str:
    named = [(f"loss{i}", v) for i, v in enumerate(obs["losses"])] + sorted(obs["grads"].items())
    return _sha([fingerprint(named).encode(), obs["rng"].numpy().tobytes()])


def observe_step0() -> str:
    _, _, model, _ = build("round1_spk")
    return step0_sha(step0(model, ragged_batch()))


def observe_r1spk_inference(root: Path) -> dict:
    """The tiny R1-spk export (tests/test_backend.make_export) and one GradTTSBackend mel from it."""
    import numpy as np
    from test_backend import SAMPLING, make_export

    from gradtts_ro.backend import GradTTSBackend
    from ro_tts_infer.contracts import SynthItem

    path = make_export(root, "round1_spk")
    weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
    b = GradTTSBackend()
    b.load(path, device="cpu", dtype="float32")
    code = sorted(b.export.speaker_ids)[1]
    (out,) = b.synthesise([SynthItem("rotts-0001", "Bună ziua, ce mai faci?", speaker=code)], SAMPLING)
    mel = np.ascontiguousarray(out.mel)
    return {"weights": fingerprint(weights.items()), "mel": _sha([str(mel.shape).encode(), mel.tobytes()])}


@pytest.mark.parametrize("arm", ARMS)
def test_existing_arm_unchanged(arm):
    assert observe(arm) == {k: EXPECTED[k][arm] for k in ("state", "rng", "config", "identity")}


@pytest.mark.cpu_threads(RECORDED_THREADS)  # tests/pinned_threads.py
def test_round1_spk_step0_unchanged():
    assert observe_step0() == EXPECTED["step0_round1_spk"]


@pytest.mark.cpu_threads(RECORDED_THREADS)  # tests/pinned_threads.py
@needs_manifest
def test_round1_spk_export_and_backend_mel_unchanged(tmp_path):
    assert observe_r1spk_inference(tmp_path) == EXPECTED["r1spk_inference"]


if __name__ == "__main__":
    import tempfile

    obs = {arm: observe(arm) for arm in ARMS}
    out = {k: {arm: obs[arm][k] for arm in ARMS} for k in ("state", "rng", "config", "identity")}
    out["step0_round1_spk"] = observe_step0()
    if VAL.exists():
        with tempfile.TemporaryDirectory() as tmp:
            out["r1spk_inference"] = observe_r1spk_inference(Path(tmp))
    print(json.dumps(out, indent=1))
