"""Hydra configs + Pydantic schema (R2): the Round arms reproduce the legacy params.py settings,
unknown keys and inconsistent arms are refused, and the adaptation sets compose as specified."""

import os
import sys
from pathlib import Path

import pytest
from omegaconf.errors import MissingMandatoryValue
from pydantic import ValidationError

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
os.environ.pop("GRADTTS_ARM", None)

import params as legacy  # noqa: E402
import train_engine  # noqa: E402
from gradtts_ro.config import ARMS  # noqa: E402


# A4 and A15 (research/26): round2_s2 and round2_s5 must name their A4′ stress-label sidecar (tests/test_s2_labels.py
# and tests/test_s5.py have the rules)
_SIDECAR = "data.stress_labels={sidecar:'/store/stress/labels.jsonl',sha256:'" + "0" * 64 + "'}"
S2_LABELS = {"round2_s2": [_SIDECAR], "round2_s5": [_SIDECAR]}


@pytest.mark.parametrize("arm", list(ARMS))
def test_round_arms_match_legacy_params(arm):
    cfg = train_engine.load_config([f"experiment={arm}", "seed=5", *S2_LABELS.get(arm, [])])
    d, m = cfg.data, cfg.model
    assert (d.stress_mode, m.n_stress) == ARMS[arm]
    for k in ("add_blank", "n_feats", "n_fft", "sample_rate", "hop_length", "win_length", "f_min", "f_max"):
        assert getattr(d, k) == getattr(legacy, k), k
    for k in (
        "n_enc_channels",
        "filter_channels",
        "filter_channels_dp",
        "n_enc_layers",
        "enc_kernel",
        "enc_dropout",
        "n_heads",
        "window_size",
        "dec_dim",
        "beta_min",
        "beta_max",
        "pe_scale",
        "out_size",
    ):
        assert getattr(m, k) == getattr(legacy, k), k
    assert cfg.optim.lr == legacy.learning_rate and cfg.engine.batch_size == legacy.batch_size == 16
    assert d.train_manifest == "/store/manifests/swara1-round1-f30751f/train.jsonl"
    e = cfg.engine
    assert e.max_steps == 500_000 and e.seed == 5 and e.mixed_precision == "no" and e.deterministic
    assert e.clip_groups == {"encoder": 1.0, "decoder": 1.0}
    assert e.compile_targets == ("encoder", "decoder.estimator")  # research/30 C4: compiled by default
    assert e.run_dir == f"/store/runs/gradtts/{arm}/seed-5" and e.run_uid == f"gradtts-{arm}-seed5"
    assert e.experiment == f"{arm.split('_')[0]}-gradtts"


def test_compile_group_sets_engine_targets():
    cfg = train_engine.load_config(["experiment=round1", "compile=inductor"])
    assert cfg.engine.compile_targets == ("encoder", "decoder.estimator")
    assert train_engine.load_config(["experiment=round1", "compile=eager"]).engine.compile_targets == ()


@pytest.mark.parametrize(
    "override",
    [
        "data.sample_rate=24000",
        "data.n_feats=100",
        "data.n_fft=2048",
        "data.hop_length=300",
        "data.win_length=800",
        "data.f_min=20",
        "data.f_max=11025",
    ],
)
def test_mel_contract_drift_is_refused(override):  # research/30 C5
    from ro_tts_data.mel_contract import CONTRACT_V1

    cfg = train_engine.load_config(["experiment=round1"]).data
    assert (cfg.sample_rate, cfg.n_feats, cfg.n_fft, cfg.hop_length, cfg.win_length, cfg.f_min, cfg.f_max) == (
        CONTRACT_V1.sample_rate,
        CONTRACT_V1.n_mels,
        CONTRACT_V1.n_fft,
        CONTRACT_V1.hop_length,
        CONTRACT_V1.win_length,
        CONTRACT_V1.fmin,
        CONTRACT_V1.fmax,
    )
    with pytest.raises(ValidationError, match=f"mel contract {CONTRACT_V1.version} needs"):
        train_engine.load_config(["experiment=round1", override])


@pytest.mark.parametrize(
    "override, message",
    [
        ("+engine.typo=1", "Extra inputs are not permitted"),
        ("+model.n_layers=3", "Extra inputs are not permitted"),
        ("model.n_stress=3", "arm round1 needs"),
        ("data.stress_mode=marks", "arm round1 needs"),
        ("engine.seed=9", "engine.seed"),
        ("engine.mixed_precision=fp16", "fp32"),
        ("model.out_size=170", "multiple of 4"),
        ("engine.compile_targets=[decoder]", "compile targets"),
    ],
)
def test_bad_configs_are_refused(override, message):
    with pytest.raises(ValidationError, match=message):
        train_engine.load_config(["experiment=round1", override])


@pytest.mark.parametrize("name, batch", [("bas_10", 4), ("bas_950", 16), ("sgs_10", 4), ("sgs_950", 16)])
def test_adaptation_sets(name, batch):
    cfg = train_engine.load_config(["experiment=round1", f"adapt={name}", "engine.init_from=/base.pt"])
    assert cfg.adapt.name == name and cfg.engine.init_from == "/base.pt"
    assert cfg.engine.export_steps == (120, 400, 1000, 4000) and cfg.engine.max_steps == 4000
    assert cfg.engine.batch_size == batch
    assert cfg.data.train_manifest.endswith(f"/adapt_{name}.jsonl")
    assert cfg.engine.run_dir == f"/store/runs/gradtts/adapt/round1/{name}/seed-1"
    assert cfg.engine.run_uid == f"gradtts-round1-adapt_{name}-seed1"
    with pytest.raises(MissingMandatoryValue):
        train_engine.load_config(["experiment=round1", f"adapt={name}"])  # init_from is required
    with pytest.raises(ValidationError, match="export_steps"):
        train_engine.load_config(
            ["experiment=round1", f"adapt={name}", "engine.init_from=/b.pt", "engine.export_steps=[400,120]"]
        )


def test_init_from_only_with_an_adaptation_set():
    with pytest.raises(ValidationError, match=r"engine\.init_from is the adaptation base"):
        train_engine.load_config(["experiment=round1", "+engine.init_from=/base.pt"])
    with pytest.raises(ValidationError, match="export_steps"):
        train_engine.load_config(["experiment=round1", "engine.max_steps=10", "engine.export_steps=[20]"])


def test_run_level_overrides_and_init_from_sha256(tmp_path):
    """unify-keys (2026-12-04): the keys the evaluation lane writes on the command line, spelled as for
    Matcha and none with a "+" (the init_from keys come with adapt=<set>); engine.init_from_sha256 reaches the
    engine config and needs engine.init_from."""
    digest = "0123456789abcdef" * 4
    cfg = train_engine.load_config(
        ["experiment=round1", "seed=7", "adapt=sgs_10", f"engine.run_dir={tmp_path / 'run'}",
         "engine.run_uid=gradtts-x-seed7", "engine.max_steps=400", "engine.max_gpu_hours=2.5",
         "engine.export_steps=[120,400]", f"engine.init_from={tmp_path / 'base'}", f"engine.init_from_sha256={digest}"]
    )  # fmt: skip
    e = cfg.engine
    assert (cfg.seed, e.seed, cfg.adapt.name) == (7, 7, "sgs_10")
    assert (e.run_dir, e.run_uid) == (str(tmp_path / "run"), "gradtts-x-seed7")
    assert (e.max_steps, e.max_gpu_hours, e.export_steps) == (400, 2.5, (120, 400))
    assert (e.init_from, e.init_from_sha256) == (str(tmp_path / "base"), digest)
    base = train_engine.load_config(["experiment=round1"]).engine
    assert (base.init_from, base.init_from_sha256, base.export_steps, base.max_gpu_hours) == (None, None, (), None)
    with pytest.raises(ValidationError, match="init_from_sha256"):  # not a sha256
        train_engine.load_config(
            ["experiment=round1", "adapt=sgs_10", "engine.init_from=/b.pt", "engine.init_from_sha256=abc"]
        )
    with pytest.raises(ValidationError, match="init_from_sha256 is set without init_from"):
        train_engine.load_config(["experiment=round1", f"+engine.init_from_sha256={digest}"])


def test_experiment_is_mandatory():
    from hydra.errors import ConfigCompositionException

    with pytest.raises(ConfigCompositionException, match="experiment"):
        train_engine.load_config(["seed=1"])
