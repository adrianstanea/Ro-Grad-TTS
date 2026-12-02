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


@pytest.mark.parametrize("arm", list(ARMS))
def test_round_arms_match_legacy_params(arm):
    cfg = train_engine.load_config([f"experiment={arm}", "seed=5"])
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
    assert e.max_steps == 1_125_000 and e.seed == 5 and e.mixed_precision == "no" and e.deterministic
    assert e.clip_groups == {"encoder": 1.0, "decoder": 1.0} and e.compile_targets == ()
    assert e.run_dir == f"/store/runs/gradtts/{arm}/seed-5" and e.run_uid == f"gradtts-{arm}-seed5"
    assert e.experiment == f"{arm.split('_')[0]}-gradtts"


def test_compile_group_sets_engine_targets():
    cfg = train_engine.load_config(["experiment=round1", "compile=inductor"])
    assert cfg.engine.compile_targets == ("encoder", "decoder.estimator")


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
    cfg = train_engine.load_config(["experiment=round1", f"adapt={name}", "adapt.init_from=/base.pt"])
    assert cfg.adapt.name == name and cfg.adapt.init_from == "/base.pt"
    assert cfg.adapt.keep_steps == (120, 400, 1000, 4000) and cfg.engine.max_steps == 4000
    assert cfg.engine.batch_size == batch
    assert cfg.data.train_manifest.endswith(f"/adapt_{name}.jsonl")
    assert cfg.engine.run_dir == f"/store/runs/gradtts/adapt/round1/{name}/seed-1"
    assert cfg.engine.run_uid == f"gradtts-round1-adapt_{name}-seed1"
    with pytest.raises(MissingMandatoryValue):
        train_engine.load_config(["experiment=round1", f"adapt={name}"])  # init_from is required
    with pytest.raises(ValidationError, match="keep_steps"):
        train_engine.load_config(
            ["experiment=round1", f"adapt={name}", "adapt.init_from=/b.pt", "adapt.keep_steps=[400,120]"]
        )


def test_experiment_is_mandatory():
    from hydra.errors import ConfigCompositionException

    with pytest.raises(ConfigCompositionException, match="experiment"):
        train_engine.load_config(["seed=1"])
