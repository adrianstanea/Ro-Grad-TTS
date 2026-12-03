"""Validated training config for Grad-TTS on the shared engine (ADR 0017 items 4 and 10).

Hydra composes ``configs/train.yaml``; the resolved tree is then validated here with
``TrainConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))`` before anything runs.
Unknown keys are refused at every level (``extra="forbid"``). No ``from __future__ import
annotations``: Pydantic resolves the annotations at class creation.
"""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from ro_tts_data.mel_contract import CONTRACT_V1
from ro_tts_train import EngineConfig

PosInt = Annotated[int, Field(ge=1)]
NonNegInt = Annotated[int, Field(ge=0)]
Name = Annotated[str, Field(min_length=1)]

# arm -> (stress_mode, n_stress); docs/ROUND1.md section 6 (same table as the legacy params.py)
ARMS = {
    "round1": ("none", 0),
    "round1_marks": ("marks", 0),
    "round2_s2": ("factorised", 3),
    "round1_spk": ("none", 0),  # R1-spk (ADR 0019 D2): round1 plus speaker ids, research/collab/orch-a/10
}
SPEAKER_ARMS = frozenset({"round1_spk"})  # the arms that condition on speaker ids (n_spks > 1)
COMPILE_TARGETS = ("encoder", "decoder.estimator")


def _contract(field: str) -> AfterValidator:
    """The value must equal ``CONTRACT_V1.<field>`` (research/30 C5): every export claims
    ``mel_contract_sha256 = CONTRACT_V1.sha256``, so the mels it was trained on must follow that contract."""
    expected = getattr(CONTRACT_V1, field)

    def check(value: int) -> int:
        if value != expected:
            raise ValueError(f"mel contract {CONTRACT_V1.version} needs {field}={expected}, got {value}")
        return value

    return AfterValidator(check)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(_Strict):
    manifest_dir: Name
    train_split: Name = Field(description="manifest file <manifest_dir>/<train_split>.jsonl")
    val_split: Name = Field(description="speaker arms: every speaker of <manifest_dir>/<val_split>.jsonl is in the map")
    stress_mode: Literal["none", "marks", "factorised"]
    add_blank: bool
    # the mel/audio settings are fixed by the shared mel contract (ro_tts_data.mel_contract.CONTRACT_V1)
    n_feats: Annotated[PosInt, _contract("n_mels")]
    n_fft: Annotated[PosInt, _contract("n_fft")]
    sample_rate: Annotated[PosInt, _contract("sample_rate")]
    hop_length: Annotated[PosInt, _contract("hop_length")]
    win_length: Annotated[PosInt, _contract("win_length")]
    f_min: Annotated[NonNegInt, _contract("fmin")]
    f_max: Annotated[PosInt, _contract("fmax")]

    @property
    def train_manifest(self) -> str:
        return f"{self.manifest_dir}/{self.train_split}.jsonl"

    @property
    def val_manifest(self) -> str:
        return f"{self.manifest_dir}/{self.val_split}.jsonl"


class ModelConfig(_Strict):
    n_enc_channels: PosInt
    filter_channels: PosInt
    filter_channels_dp: PosInt
    n_heads: PosInt
    n_enc_layers: PosInt
    enc_kernel: PosInt
    enc_dropout: Annotated[float, Field(ge=0, lt=1)]
    window_size: PosInt
    dec_dim: PosInt
    beta_min: Annotated[float, Field(gt=0)]
    beta_max: Annotated[float, Field(gt=0)]
    pe_scale: PosInt
    n_stress: NonNegInt
    n_spks: PosInt = Field(description="1: no speaker input; > 1: speaker ids of the base training speakers")
    spk_emb_dim: PosInt = Field(description="speaker embedding width (upstream Grad-TTS: 64)")
    out_size: Annotated[int, Field(ge=4, multiple_of=4, description="decoder crop in frames (2 U-Net downsamplings)")]


class OptimConfig(_Strict):
    lr: Annotated[float, Field(gt=0)]


class AdaptConfig(_Strict):
    """An adaptation set. Its base is ``engine.init_from`` (weights only, the optimizer starts fresh) and
    its kept weights are ``engine.export_steps`` (run_dir/exports/)."""

    name: Name


class TrainConfig(_Strict):
    model_name: Literal["gradtts"]
    arm: Literal["round1", "round1_marks", "round2_s2", "round1_spk"]
    seed: NonNegInt
    run_root: Name
    run_name: Name
    data: DataConfig
    model: ModelConfig
    optim: OptimConfig
    engine: EngineConfig
    adapt: AdaptConfig | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "TrainConfig":
        if (self.data.stress_mode, self.model.n_stress) != ARMS[self.arm]:
            raise ValueError(
                f"arm {self.arm} needs (stress_mode, n_stress) = {ARMS[self.arm]}, "
                f"got ({self.data.stress_mode}, {self.model.n_stress})"
            )
        if (self.model.n_spks > 1) != (self.arm in SPEAKER_ARMS):
            raise ValueError(f"arm {self.arm} needs model.n_spks {'> 1' if self.arm in SPEAKER_ARMS else '= 1'}")
        if self.engine.seed != self.seed:
            raise ValueError(f"engine.seed {self.engine.seed} != seed {self.seed}")
        if self.engine.mixed_precision != "no":
            raise ValueError("Grad-TTS trains in fp32 (MAS log-prior and the VP-SDE need it)")
        if set(self.engine.compile_targets) - set(COMPILE_TARGETS):
            raise ValueError(f"compile targets must be among {COMPILE_TARGETS}")
        if (self.adapt is None) != (self.engine.init_from is None):
            raise ValueError("engine.init_from is the adaptation base: set exactly when adapt is")
        steps = self.engine.export_steps
        if list(steps) != sorted(set(steps)) or (steps and steps[-1] > self.engine.max_steps):
            raise ValueError(f"engine.export_steps must be increasing and <= engine.max_steps: {steps}")
        return self

    def identity_config(self) -> dict:
        """The trajectory-shaping settings outside the engine (the engine hashes its own)."""
        return self.model_dump(mode="json", include={"model_name", "arm", "data", "model", "optim"})
