"""M4b synthesis backend (``gradtts_ro.backend.GradTTSBackend``) against ro_tts_infer's conformance kit.

CRITERIA (fixed before the backend was first run):

- Default inference unchanged: ``GradTTS.forward`` without a generator draws only ``randn_like(mu_y)`` from
  the global RNG (the RNG state afterwards equals that of one such draw on a tensor of mu_y's shape and
  layout: the reverse ODE with ``stoc=False`` draws nothing) and is deterministic under a fixed global seed.
  (Bitwise equality with the pre-change commit ba179d5 was checked once on staria, outside this suite.)
- Generator path: the global RNG is untouched; the same generator seed gives the same mel, another seed
  another mel (the encoder output doesn't depend on it). ``stoc=True`` with a generator is refused.
- Conformance: ``ro_tts_infer.testing.check_backend`` passes on genuine ``ro_tts.export/1`` files written by
  the engine (tiny dims, 2 steps on real round1 rows, CPU) for the round1, round1_marks, round2_s2 and
  round1_spk arms.
- Seeding: the backend's mel equals a direct ``GradTTS.forward`` with
  ``generator=Generator().manual_seed(item_seed(seed, item_id))``, bit for bit.
- Text path: for real round1 manifest rows, ``backend.encode(row["text"])`` gives the tokens and stress ids
  that the training dataset (``data.TextMelDataset.get_pair``) builds from the frozen manifest phonemes, for
  every stress mode; factorised stress ids are not all zero.
- Refusals: dtype float16, an unknown solver / missing nfe / temperature <= 0 / unsupported sampling fields,
  another frontend version, an unknown stress_mode, a speaker on a single-speaker export, a speaker code
  that disagrees with speaker_id.
- H2.1 oracle stress (``SynthItem.stress_override``, added after M4b): ``check_backend(..., check_stress=True)``
  passes for every arm (a ``none`` export refuses any override; marks/factorised: moving the stress of
  *joacă* changes the mel and a syllable mismatch is refused). An override that equals espeak-ng's own stress
  gives the same mel bit for bit; a bad override refuses the whole request before any item is synthesised.
"""

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import train_engine  # noqa: E402
from gradtts_ro.adapter import GradTTSAdapter  # noqa: E402
from gradtts_ro.backend import GradTTSBackend  # noqa: E402
from ro_tts_infer.backend import item_seed  # noqa: E402
from ro_tts_infer.contracts import SamplingSpec, StressTarget, SynthItem  # noqa: E402
from ro_tts_infer.testing import check_backend  # noqa: E402

VAL = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
needs_manifest = pytest.mark.skipif(not VAL.exists(), reason="round1 manifest not mounted")
# small dims so an engine run on the CPU takes seconds; every other setting is the arm's own
TINY = (
    "model.n_enc_channels=32", "model.filter_channels=64", "model.filter_channels_dp=32", "model.n_enc_layers=1",
    "model.dec_dim=16", "model.spk_emb_dim=16",
)  # fmt: skip
N_SPK = 4
SAMPLING = SamplingSpec(seed=7, nfe=4, temperature=1.0)


def tiny_model(arm="round1", n_spks=None):
    overrides = [f"experiment={arm}", *TINY] + ([f"model.n_spks={n_spks}"] if n_spks else [])
    cfg = train_engine.load_config(overrides)
    return GradTTSAdapter(cfg).build_model().eval()


# --- default inference unchanged (no engine, no data) -------------------------------------------------------


def _inputs():
    x = torch.tensor([[5, 179, 40, 179, 61, 179, 12, 179, 70]], dtype=torch.long)
    return x, torch.tensor([x.shape[1]])


def test_default_forward_draws_only_randn_like_mu_y_from_the_global_rng():
    torch.manual_seed(0)
    model = tiny_model()
    x, x_lengths = _inputs()

    torch.manual_seed(11)
    enc, dec, _ = model(x, x_lengths, n_timesteps=3, temperature=1.5)
    after_default = torch.get_rng_state()
    torch.manual_seed(11)
    # z = mu_y + randn_like(mu_y) / temperature; mu_y is (1, 80, T padded to the U-Net's multiple), a transposed
    # matmul output, and randn_like keeps that layout (which decides how the CPU generator is consumed)
    torch.randn_like(torch.empty(1, _padded(dec.shape[2]), 80).transpose(1, 2))
    assert torch.equal(after_default, torch.get_rng_state()), "the default path draws something besides z"
    torch.manual_seed(11)
    enc2, dec2, _ = model(x, x_lengths, n_timesteps=3, temperature=1.5)
    assert torch.equal(enc, enc2) and torch.equal(dec, dec2)


def test_generator_path_leaves_the_global_rng_alone_and_follows_its_seed():
    torch.manual_seed(0)
    model = tiny_model()
    x, x_lengths = _inputs()
    torch.manual_seed(999)
    before = torch.get_rng_state()
    runs = [
        model(x, x_lengths, n_timesteps=3, temperature=1.5, generator=torch.Generator().manual_seed(s))
        for s in (5, 5, 6)
    ]
    assert torch.equal(before, torch.get_rng_state()), "the generator path consumed the global RNG"
    (enc_a, dec_a, _), (enc_b, dec_b, _), (enc_c, dec_c, _) = runs
    assert torch.equal(dec_a, dec_b) and torch.equal(enc_a, enc_c)
    assert not torch.equal(dec_a, dec_c)


def _padded(n):
    from gradtts_ro.model.utils import fix_len_compatibility

    return fix_len_compatibility(n)


def test_stochastic_sampler_with_a_generator_is_refused():
    model = tiny_model()
    with pytest.raises(ValueError, match="stoc"):
        model(*_inputs(), n_timesteps=2, stoc=True, generator=torch.Generator().manual_seed(1))


# --- tiny exports through the real engine -------------------------------------------------------------------


def _write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _val_rows():
    return [json.loads(line) for line in VAL.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_export(root: Path, arm: str) -> Path:
    """A genuine ro_tts.export/1 file: train_engine.py, tiny dims, 2 steps on 4 real round1 rows, CPU."""
    rows = _val_rows()
    if arm == "round1_spk":  # one row from each of N_SPK speakers, so the map has N_SPK ids
        by_spk = defaultdict(list)
        for r in rows:
            by_spk[r["speaker"]].append(r)
        rows = [by_spk[s][0] for s in sorted(by_spk)[:N_SPK]]
    else:
        rows = rows[:4]
    manifests = root / "manifests"
    manifests.mkdir(parents=True)
    _write(manifests / "train.jsonl", rows)
    _write(manifests / "val.jsonl", rows)
    run_dir = root / "run"
    cmd = [
        sys.executable, "train_engine.py", f"experiment={arm}", "seed=3", f"data.manifest_dir={manifests}",
        *TINY, *([f"model.n_spks={N_SPK}"] if arm == "round1_spk" else []), "engine.batch_size=2",
        "engine.max_steps=2", "engine.save_every=2", "engine.log_every=1", "engine.num_workers=0",
        f"engine.run_dir={run_dir}", "engine.deterministic=false", "compile=eager",
    ]  # fmt: skip
    env = dict(os.environ)
    env.pop("MLFLOW_TRACKING_URI", None)
    res = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True, timeout=1800)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-4000:]
    index = json.loads((run_dir / "exports" / "index.json").read_text())
    assert [e["step"] for e in index["exports"]] == [2]
    return run_dir / "exports" / index["exports"][0]["file"]


ARMS = ("round1", "round1_marks", "round2_s2", "round1_spk")


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    return {arm: make_export(tmp_path_factory.mktemp(arm), arm) for arm in ARMS}


@needs_manifest
@pytest.mark.parametrize("arm", ARMS)
def test_check_backend(exports, arm):
    summary = check_backend(GradTTSBackend, exports[arm], check_stress=True)
    assert summary["items"] == 3 and all(n > 0 for n in summary["frames"].values())
    assert (summary["speaker"] is None) == (arm != "round1_spk")


@needs_manifest
@pytest.mark.parametrize("arm", ["round2_s2", "round1_spk"])
def test_backend_noise_is_the_item_seeded_generator(exports, arm):
    b = GradTTSBackend()
    b.load(exports[arm], device="cpu", dtype="float32")
    code = sorted(b.export.speaker_ids)[1] if b.export.n_spks > 1 else None
    row = b.export.speaker_row(code)
    item = SynthItem("rotts-0001", "Bună ziua, ce mai faci?", speaker_id=row, speaker=code)
    (out,) = b.synthesise([item], SAMPLING)
    tokens, stress = b.encode(item.text)
    _, y, _ = b.model(
        torch.tensor([tokens]), torch.tensor([len(tokens)]), n_timesteps=4, temperature=1.0,
        spk=None if row is None else torch.tensor([row]), stress=torch.tensor([stress]),
        generator=torch.Generator().manual_seed(item_seed(7, item.item_id)),
    )  # fmt: skip
    assert out.failure is None and out.mel.dtype == np.float32
    assert np.array_equal(out.mel, y[0].numpy())


@needs_manifest
@pytest.mark.parametrize("arm", ["round1", "round1_marks", "round2_s2"])
def test_text_path_matches_the_training_dataset(exports, arm):
    from data import TextMelDataset

    b = GradTTSBackend()
    b.load(exports[arm], device="cpu", dtype="float32")
    rows = _val_rows()[:4]
    ds = TextMelDataset(VAL, None, b.cfg.data.add_blank, stress_mode=b.export.stress_mode)
    for row in rows:
        x, _, s = ds.get_pair(row)
        tokens, stress = b.encode(row["text"])
        assert tokens == x.tolist() and stress == s.tolist(), row["id"]
    if arm == "round2_s2":
        assert any(any(b.encode(r["text"])[1]) for r in rows), "factorised stress ids are all zero"
    else:
        assert not any(any(b.encode(r["text"])[1]) for r in rows)


def _patched(src: Path, dst: Path, **changes) -> Path:
    state = torch.load(src, weights_only=True)
    for key, value in changes.items():
        state[key] = value
    torch.save(state, dst)
    return dst


@needs_manifest
def test_refusals(exports, tmp_path):
    b = GradTTSBackend()
    with pytest.raises(ValueError, match="fp32"):
        b.load(exports["round1"], device="cpu", dtype="float16")
    b.load(exports["round1"], device="cpu", dtype="float32")
    item = SynthItem("a", "Bună ziua.")
    for bad in (
        {"solver": "dpm2"}, {"nfe": None}, {"temperature": 0.0}, {"temperature": None}, {"top_k": 5},
        {"cfg_strength": 2.0},
    ):  # fmt: skip
        with pytest.raises(ValueError):
            list(b.synthesise([item], SAMPLING.model_copy(update=bad)))
    assert len(list(b.synthesise([item], SAMPLING.model_copy(update={"solver": "euler"})))) == 1
    with pytest.raises(ValueError, match="no speaker ids"):
        list(b.synthesise([SynthItem("a", "Bună ziua.", speaker="bas")], SAMPLING))

    src = exports["round1"]
    fe = torch.load(src, weights_only=True)["frontend"]
    other_version = _patched(src, tmp_path / "v.pt", frontend=fe | {"version": "ro-frontend-2"})
    with pytest.raises(ValueError, match="frontend"):
        GradTTSBackend().load(other_version, device="cpu", dtype="float32")
    unknown_mode = _patched(src, tmp_path / "s.pt", frontend=fe | {"stress_mode": "oracle"})
    with pytest.raises(ValueError, match="stress_mode"):
        GradTTSBackend().load(unknown_mode, device="cpu", dtype="float32")

    spk = GradTTSBackend()
    spk.load(exports["round1_spk"], device="cpu", dtype="float32")
    a, c = sorted(spk.export.speaker_ids)[:2]
    with pytest.raises(ValueError, match="is row"):
        list(spk.synthesise([SynthItem("a", "Bună.", speaker_id=spk.export.speaker_ids[a], speaker=c)], SAMPLING))
    with pytest.raises(ValueError, match="needs speaker_id"):
        list(spk.synthesise([SynthItem("a", "Bună.")], SAMPLING))
    (by_code,) = spk.synthesise([SynthItem("a", "Bună.", speaker=a)], SAMPLING)
    (by_row,) = spk.synthesise([SynthItem("a", "Bună.", speaker_id=spk.export.speaker_ids[a])], SAMPLING)
    assert np.array_equal(by_code.mel, by_row.mel)


JOACA = "Copiii se joacă în parc."
JOA_CA = ("joa", "că")


@needs_manifest
@pytest.mark.parametrize("arm", ["round1", "round1_spk"])
def test_none_export_refuses_any_stress_override(exports, arm):
    b = GradTTSBackend()
    b.load(exports[arm], device="cpu", dtype="float32")
    code = sorted(b.export.speaker_ids)[0] if b.export.n_spks > 1 else None
    row = b.export.speaker_row(code)
    for override in ((StressTarget("joacă", JOA_CA, 1),), ()):
        item = SynthItem("s", JOACA, speaker_id=row, speaker=code, stress_override=override)
        with pytest.raises(ValueError, match="stress_mode='none'"):
            list(b.synthesise([item], SAMPLING))


@needs_manifest
@pytest.mark.parametrize("arm", ["round1_marks", "round2_s2"])
def test_stress_override_path(exports, arm):
    b = GradTTSBackend()
    b.load(exports[arm], device="cpu", dtype="float32")
    plain = SynthItem("s", JOACA)
    same = SynthItem("s", JOACA, stress_override=(StressTarget("joacă", JOA_CA, 1),))  # espeak-ng's own stress
    moved = SynthItem("s", JOACA, stress_override=(StressTarget("joacă", JOA_CA, 2),))
    (a,), (b_same,), (c,) = (list(b.synthesise([it], SAMPLING)) for it in (plain, same, moved))
    assert np.array_equal(a.mel, b_same.mel)
    assert a.mel.shape != c.mel.shape or not np.array_equal(a.mel, c.mel)
    tokens, stress = b.encode(JOACA)
    moved_tokens, moved_stress = b.encode(JOACA, moved.stress_override)
    if arm == "round2_s2":  # factorised: only the stress ids move
        assert moved_tokens == tokens and moved_stress != stress
    else:  # marks: only the ˈ tokens move
        assert moved_tokens != tokens and len(moved_tokens) == len(tokens) and moved_stress == stress
    # a bad override anywhere refuses the request before any item is synthesised
    bad = SynthItem("t", JOACA, stress_override=(StressTarget("joacă", ("jo", "a", "că"), 2),))
    outputs = b.synthesise([plain, bad], SAMPLING)
    with pytest.raises(ValueError, match="one nucleus"):
        next(outputs)
    missing = SynthItem("t", JOACA, stress_override=(StressTarget("joc", ("joc",), 1),))
    with pytest.raises(ValueError, match="not in the text"):
        list(b.synthesise([plain, missing], SAMPLING))
