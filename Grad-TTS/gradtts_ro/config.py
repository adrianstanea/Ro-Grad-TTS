"""Validated training config for Grad-TTS on the shared engine (ADR 0017 items 4 and 10).

Hydra composes ``configs/train.yaml``; the resolved tree is then validated here with
``TrainConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))`` before anything runs.
Unknown keys are refused at every level (``extra="forbid"``). No ``from __future__ import
annotations``: Pydantic resolves the annotations at class creation.
"""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_serializer, model_validator

from ro_tts_data.mel_contract import CONTRACT_V1
from ro_tts_frontend.s2_labels import A4_RULE
from ro_tts_train import EngineConfig

PosInt = Annotated[int, Field(ge=1)]
NonNegInt = Annotated[int, Field(ge=0)]
Name = Annotated[str, Field(min_length=1)]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

# arm -> (stress_mode, n_stress); docs/ROUND1.md section 6 (same table as the legacy params.py)
ARMS = {
    "round1": ("none", 0),
    "round1_marks": ("marks", 0),
    # S2 = R1-spk plus factorised stress ids (research/26 §3.1); 4 ids since A15 b: 0 unstressed, 1 primary,
    # 2 secondary, 3 unknown (the A4′ labels' homograph, OOV and alignment abstentions)
    "round2_s2": ("factorised", 4),
    "round1_spk": ("none", 0),  # R1-spk (ADR 0019 D2): round1 plus speaker ids, research/collab/orch-a/10
    "round2_s5": ("factorised", 0),  # S5 (research/35 §2): R1-spk plus stress ids into the duration predictor only
    "round3_g2": ("none", 0),  # G2 (research/35 §6): R1-spk with the decoder trained by OT-CFM (model.objective)
}
# The arms that condition on speaker ids (n_spks > 1): R1-spk, and S2 and S5, whose control is R1-spk (research/26
# §3.1, research/35 §2).
SPEAKER_ARMS = frozenset({"round1_spk", "round2_s2", "round2_s5", "round3_g2"})
DP_STRESS_ARMS = frozenset({"round2_s5"})  # the arms with model.dp_stress (and only they)
G2_ARMS = frozenset({"round3_g2"})  # the arms with model.objective (and only they)
G2_SIGMA_MIN = 1e-4  # round3_g2's sigma_min, exactly (THESIS, G2 brief §10 answer 1; Matcha configs/model/cfm)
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


class StressLabelsConfig(_Strict):
    """``data.stress_labels``: the A4′ labeller sidecar the S2 arm trains on (research/26 A4 and A15, ADR 0021
    item 5 and its addendum; schema 3, built by ``python -m ro_tts_frontend.sidecar_build``); ``sha256`` is its
    content hash, checked when the dataset loads it and recorded in the run identity as ``stress_labels_sha256``."""

    sidecar: Name
    sha256: Sha256


# The escape hatch for tests and gates only: factorised stress ids from espeak-ng's own marks (ids 0-2), as before A4.
ESPEAK_LEGACY = "espeak_legacy"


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
    stress_labels: StressLabelsConfig | None = Field(None, description="the A4′ sidecar; required by factorised arms")
    stress_labels_source: Literal["espeak_legacy"] | None = Field(
        None,
        description="TESTS AND GATES ONLY: factorised stress from espeak-ng's marks (no sidecar); refused on any "
        "MLflow-tracked run (engine.experiment set), so never in a registered run; set with a '+' override",
    )

    @model_serializer(mode="wrap")
    def _omit_unset_stress_labels(self, handler):
        """No ``stress_labels``/``stress_labels_source`` keys while unset, so the other arms' resolved config, run
        identity and export config stay what they were before A4."""
        data = handler(self)
        for key in ("stress_labels", "stress_labels_source"):
            if getattr(self, key) is None:
                data.pop(key, None)
        return data

    @property
    def train_manifest(self) -> str:
        return f"{self.manifest_dir}/{self.train_split}.jsonl"

    @property
    def val_manifest(self) -> str:
        return f"{self.manifest_dir}/{self.val_split}.jsonl"


class DPStressConfig(_Strict):
    """``model.dp_stress`` (S5, research/35 §2): ``nn.Embedding(n, dim)`` of the per-token stress ids, the same 4 as
    S2's since research/26 A15 (b) (0 unstressed, 1 primary, 2 secondary, 3 unknown), concatenated to the duration
    predictor's detached input through ``dim`` zero-initialised extra input channels of its first layer. The embedding
    is drawn from a seed derived from the run seed (``gradtts_ro.adapter.dp_stress_seed``) without touching the
    global RNG."""

    n: Literal[4]
    dim: PosInt


class CFMObjective(_Strict):
    """``model.objective`` (G2, research/35 §6, docs/collab/contract/G2-brief.md): the decoder (the same U-Net, no
    new parameters) is trained with OT-CFM (Matcha's ``BASECFM.compute_loss``, from the start ``mu + eps``) instead of
    score matching, and sampled with forward Euler. Unset (the default) is score diffusion, unchanged."""

    name: Literal["cfm"]
    sigma_min: Annotated[float, Field(gt=0, lt=1)]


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
    dp_stress: DPStressConfig | None = Field(None, description="S5: stress ids into the duration predictor only")
    objective: CFMObjective | None = Field(None, description="G2: the decoder's objective; unset = score diffusion")

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler):
        """No ``dp_stress`` or ``objective`` key while unset, so every other arm's resolved config, run identity and
        export config stay what they were before S5 and G2."""
        data = handler(self)
        for key in ("dp_stress", "objective"):
            if getattr(self, key) is None:
                data.pop(key, None)
        return data

    @property
    def needs_stress_ids(self) -> bool:
        """Whether the model takes per-token stress ids: S2 (``n_stress > 0``, into the phoneme embedding) or S5
        (``dp_stress``, into the duration predictor only). Both take them from the A4′ sidecar."""
        return self.n_stress > 0 or self.dp_stress is not None

    @property
    def n_stress_ids(self) -> int:
        """The rows of the model's stress embedding, which the A4′ sidecar's or labeller's ids must fit
        (``check_n_stress``): ``dp_stress.n`` for S5 (whose encoder has ``n_stress`` 0), else ``n_stress``."""
        return self.n_stress if self.dp_stress is None else self.dp_stress.n


class OptimConfig(_Strict):
    lr: Annotated[float, Field(gt=0)]


class AdaptConfig(_Strict):
    """An adaptation set. Its base is ``engine.init_from`` (weights only, the optimizer starts fresh) and
    its kept weights are ``engine.export_steps`` (run_dir/exports/)."""

    name: Name


class TrainConfig(_Strict):
    model_name: Literal["gradtts"]
    arm: Literal["round1", "round1_marks", "round2_s2", "round1_spk", "round2_s5", "round3_g2"]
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
        m = self.model
        if m.objective is not None and (m.dp_stress is not None or m.n_stress > 0):
            raise ValueError(
                "model.objective (G2, OT-CFM) is its own arm: refused with model.dp_stress (S5) or model.n_stress > 0 "
                "(S2)"
            )
        if (self.data.stress_mode, self.model.n_stress) != ARMS[self.arm]:
            raise ValueError(
                f"arm {self.arm} needs (stress_mode, n_stress) = {ARMS[self.arm]}, "
                f"got ({self.data.stress_mode}, {self.model.n_stress})"
            )
        if (self.model.dp_stress is not None) != (self.arm in DP_STRESS_ARMS):
            raise ValueError(
                f"arm {self.arm} {'needs' if self.arm in DP_STRESS_ARMS else 'takes no'} model.dp_stress "
                "(S5: stress ids into the duration predictor only)"
            )
        if (m.objective is not None) != (self.arm in G2_ARMS):
            raise ValueError(
                f"arm {self.arm} {'needs' if self.arm in G2_ARMS else 'takes no'} model.objective "
                "(G2: the decoder trained with OT-CFM)"
            )
        if self.arm in G2_ARMS and m.objective.sigma_min != G2_SIGMA_MIN:
            raise ValueError(
                f"arm {self.arm} needs model.objective.sigma_min = {G2_SIGMA_MIN} exactly (THESIS, G2 brief §10 answer "
                f"1), got {m.objective.sigma_min}"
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
        self._check_stress_labels()
        return self

    def _check_stress_labels(self) -> None:
        """A4 and A15: a model that takes stress ids (S2's embedding, S5's duration predictor:
        ``model.needs_stress_ids``) reads them from stress_mode factorised and needs the A4′ labeller sidecar (or, in
        tests and gates only, the espeak_legacy hatch); the other arms have no stress ids, so they refuse both."""
        d = self.data
        if self.model.needs_stress_ids != (d.stress_mode == "factorised"):
            raise ValueError(
                f"stress_mode {d.stress_mode} with n_stress={self.model.n_stress}, dp_stress={self.model.dp_stress}: "
                "stress ids (stress_mode factorised) exactly when the model takes them (n_stress > 0 or dp_stress)"
            )
        if not self.model.needs_stress_ids:
            if d.stress_labels is not None or d.stress_labels_source is not None:
                raise ValueError(
                    f"stress_mode {d.stress_mode} has no stress ids: data.stress_labels and "
                    "data.stress_labels_source are refused (only stress_mode factorised takes them)"
                )
            return
        if d.stress_labels is None and d.stress_labels_source is None:
            raise ValueError(
                f"arm {self.arm} (stress_mode factorised) needs data.stress_labels={{sidecar: <path>, sha256: <hex>}}: "
                f"{A4_RULE}"
            )
        if d.stress_labels is not None and d.stress_labels_source is not None:
            raise ValueError("data.stress_labels and data.stress_labels_source=espeak_legacy are exclusive")
        if d.stress_labels_source == ESPEAK_LEGACY and self.engine.experiment is not None:
            raise ValueError(
                "data.stress_labels_source=espeak_legacy (espeak-ng's own stress) is for tests and gates only: "
                f"refused on an MLflow-tracked run (engine.experiment={self.engine.experiment!r}); {A4_RULE}"
            )

    def identity_config(self) -> dict:
        """The trajectory-shaping settings outside the engine (the engine hashes its own). The A4′ sidecar enters
        as ``stress_labels_sha256`` (its content, not where it lies)."""
        out = self.model_dump(mode="json", include={"model_name", "arm", "data", "model", "optim"})
        labels = out["data"].pop("stress_labels", None)
        if labels is not None:
            out["stress_labels_sha256"] = labels["sha256"]
        return out
