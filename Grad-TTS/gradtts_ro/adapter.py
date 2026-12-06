"""Grad-TTS adapter for the shared training engine (ro_tts_train.Engine, ADR 0017 item 1).

The step is the verified ``train_round1.py`` step: ``compute_loss`` on the decoder crop, the sum of
the duration, prior and diffusion losses, Adam; the engine clips the encoder and decoder gradients
separately (max norm 1 each, ``clip_groups``). tests/test_porting_gate.py checks the two bit for bit.

R1-spk (``n_spks > 1``, ADR 0019 D2): the upstream speaker embedding conditions the encoder, ``proj_m``,
the duration predictor and the decoder, unchanged. An adaptation appends one embedding row, the mean
of the base's trained rows, for the adaptation speaker (research/collab/orch-a/10, "Adaptation protocol").

Adaptation bases come through the engine (``EngineConfig.init_from``, M0-M1 item d): ``check_init``
refuses a base before anything is pinned, ``init_weights`` loads it (strict) into the fresh model.
``export_state`` is the metadata every export carries (M0-M1 brief, "Export metadata"); an S2 run on A4′ labels
(research/26 A4 and A15) adds ``frontend.stress_labeller`` = ``{id, sha256, header}``: the sidecar header's labeller id,
the sidecar's sha256 and its full header, which an inference-time labeller must reproduce (``gradtts_ro.backend``).

S5 (``model.dp_stress``, research/35 §2): the model gets ``dp_stress=(n, dim, dp_stress_seed(seed))``; its stress
embedding is drawn from that derived seed without touching the global RNG, so every other weight is R1-spk's. The
data path, the export metadata and the adaptation checks are S2's (the A4′ sidecar, 4 ids).

G2 (``model.objective``, research/35 §6, docs/collab/contract/G2-brief.md): the decoder gets ``objective={name: cfm,
sigma_min}`` and trains with OT-CFM; nothing else changes (no new parameter, R1-spk's draws). The total is still
dur + prior + decoder loss with weight 1; the decoder loss is logged as ``cfm_loss`` instead of ``diff`` (THESIS §10
answer 3: a different quantity, not comparable with R1-spk's score loss), and the identity records the objective
(``TrainConfig.identity_config``). G2's weights have R1-spk's names and shapes, so nothing in them tells the two
apart: a G2 engine checkpoint records its arm in the adapter state (G2 only: the other arms' checkpoints are
unchanged), and ``check_init`` refuses, for a G2 run, a base whose arm it can't read.
"""

import hashlib

import torch

from gradtts_ro.config import G2_ARMS, SPEAKER_ARMS, TrainConfig
from gradtts_ro.model import GradTTS
from gradtts_ro.text_processing import symbols
from ro_tts_data.mel_contract import CONTRACT_V1, MelNormalisation
from ro_tts_data.speakers import SpeakerMap
from ro_tts_frontend import FRONTEND_VERSION
from ro_tts_frontend.s2_labels import StressLabelStore, check_base_labeller
from ro_tts_train import TrainAdapter
from ro_tts_train.init_from import weights_of

FRONTEND_NAME = "ro_tts_frontend"
DP_STRESS_SEED_SALT = "ro-tts/s5/dp_stress"
MEL_NORMALISATION = MelNormalisation(kind="none")  # Grad-TTS trains on the contract mels as they are


def dp_stress_seed(seed: int) -> int:
    """S5: the seed of the duration-predictor stress embedding, derived from the run seed (the same rule in both
    forks): the first 8 bytes of sha256("ro-tts/s5/dp_stress/<seed>"), big-endian, as a 63-bit integer."""
    digest = hashlib.sha256(f"{DP_STRESS_SEED_SALT}/{seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


class GradTTSAdapter(TrainAdapter):
    def __init__(
        self, cfg: TrainConfig, speakers: SpeakerMap | None = None, stress_labels: StressLabelStore | None = None
    ):
        """``stress_labels``: the loaded A4′ sidecar of an S2 or S5 run (training); the backend builds the model
        without."""
        if (speakers is None) != (cfg.model.n_spks == 1):
            raise ValueError(f"n_spks={cfg.model.n_spks} needs {'no ' if cfg.model.n_spks == 1 else 'a '}speaker map")
        want = cfg.data.stress_labels
        if stress_labels is not None and (want is None or stress_labels.sha256 != want.sha256):
            raise ValueError("the stress-label sidecar is not the one data.stress_labels names")
        self.cfg, self.speakers, self.stress_labels = cfg, speakers, stress_labels

    def build_model(self) -> GradTTS:
        c = self.cfg.model
        # no speaker input (n_spks=1, no speaker embedding) as in train_round1.py, or the R1-spk ids
        model = GradTTS(
            len(symbols) + 1,  # + the blank token, id len(symbols)
            self.speakers.n_rows if self.speakers else 1,
            c.spk_emb_dim if self.speakers else None,
            c.n_enc_channels,
            c.filter_channels,
            c.filter_channels_dp,
            c.n_heads,
            c.n_enc_layers,
            c.enc_kernel,
            c.enc_dropout,
            c.window_size,
            self.cfg.data.n_feats,
            c.dec_dim,
            c.beta_min,
            c.beta_max,
            c.pe_scale,
            n_stress=c.n_stress,
            dp_stress=None if c.dp_stress is None else (c.dp_stress.n, c.dp_stress.dim, dp_stress_seed(self.cfg.seed)),
            objective=None if c.objective is None else c.objective.model_dump(),
        )
        return model

    def check_init(self, state: dict) -> None:
        """Refuse an adaptation base (before the engine pins it): one trained for another arm (when it
        records its arm), one whose speaker-map presence doesn't fit this arm (a speaker arm needs one,
        the other arms refuse one), an adaptation (its own map has an adaptation speaker, or it was itself
        started from init_from), for a speaker arm, a base whose speakers differ from this run's map, and a base
        whose A4′ stress labeller isn't this run's (``ro_tts_frontend.s2_labels.check_base_labeller``): its export's
        ``frontend.stress_labeller`` presence must equal ``data.stress_labels`` being set and, when both exist, its
        sidecar sha256 and header must be this run's; an S2 run refuses a base that records no labeller (an engine
        checkpoint or bare weights, not an export); a G2 run refuses a base that records no arm (bare weights, or an
        engine checkpoint of another arm: only G2's record theirs), since G2 and R1-spk weights look the same."""
        arm = self.cfg.arm
        base_arm = (  # pre-M0-M1 kept / M0-M1 export / G2 engine checkpoint
            state.get("arm") or (state.get("config") or {}).get("arm") or (state.get("adapter") or {}).get("arm")
        )
        if base_arm is None and arm in G2_ARMS:
            raise RuntimeError(
                f"the init_from base records no arm (bare weights, or an engine checkpoint of an arm other than G2): "
                f"arm {arm} adapts only from a base that records it (its exports and engine checkpoints)"
            )
        if base_arm is not None and base_arm != arm:
            raise RuntimeError(f"the init_from base was trained for arm {base_arm}, not {arm}")
        base_map = SpeakerMap.from_checkpoint(state)
        if (base_map is not None) != (arm in SPEAKER_ARMS):
            what = "has a speaker map (a speaker-id base)" if base_map else "has no speaker map"
            raise RuntimeError(f"the init_from base {what}: not a base for arm {arm}")
        if base_map is not None and base_map.adapt_speaker is not None:
            raise RuntimeError(f"the init_from base is an adaptation of {base_map.adapt_speaker!r}, not a base")
        if (state.get("identity") or {}).get("init_from_sha256") is not None:
            raise RuntimeError("the init_from base was itself started from init_from (an adaptation), not a base")
        if base_map is not None and base_map.speakers != self.speakers.speakers:
            raise RuntimeError("the init_from base's speakers differ from this run's speaker map")
        labels = self.cfg.data.stress_labels
        check_base_labeller(
            state,
            self.stress_labels,
            sidecar_sha256=None if labels is None else labels.sha256,
            where="the init_from base",
        )

    def init_weights(self, model: GradTTS, state: dict) -> None:
        """Adaptation: the base weights (strict), plus the mean speaker row for an R1-spk adaptation speaker."""
        weights = weights_of(state)
        if self.speakers is not None and self.speakers.adapt_speaker is not None:
            weights = self.speakers.with_mean_row(weights)
        model.load_state_dict(weights)

    def configure_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        return torch.optim.Adam(model.parameters(), lr=self.cfg.optim.lr)

    def training_step(self, model: GradTTS, batch: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dur, prior, diff = model.compute_loss(
            batch["x"],
            batch["x_lengths"],
            batch["y"],
            batch["y_lengths"],
            spk=batch.get("spk"),
            out_size=self.cfg.model.out_size,
            stress=batch.get("stress"),
        )
        decoder_key = "diff" if self.cfg.model.objective is None else "cfm_loss"  # G2: THESIS §10 answer 3
        return dur + prior + diff, {"dur": dur, "prior": prior, decoder_key: diff}

    def export_state(self) -> dict:
        """Merged into every export: frontend (with ``stress_labeller`` for an S2 run on A4′ labels), mel contract
        and normalisation, ``n_spks``, and for the speaker arms the speaker map (``SpeakerMap.export_state()``, the
        adaptation's mean row included)."""
        frontend = {"name": FRONTEND_NAME, "version": FRONTEND_VERSION, "stress_mode": self.cfg.data.stress_mode}
        if self.cfg.data.stress_labels is not None:
            if self.stress_labels is None:
                raise RuntimeError(
                    "an S2 export needs the loaded stress-label sidecar (GradTTSAdapter(stress_labels=))"
                )
            frontend["stress_labeller"] = self.stress_labels.export_state()
        out = {
            "frontend": frontend,
            "mel_contract_sha256": CONTRACT_V1.sha256,
            "mel_normalisation": MEL_NORMALISATION.model_dump(mode="json"),
            "n_spks": 1,
        }
        return out | (self.speakers.export_state() if self.speakers else {})

    def state_dict(self) -> dict:
        """The speaker map, in every checkpoint (empty for the arms without speaker ids), and for G2 its arm."""
        out = self.speakers.state() if self.speakers else {}
        return out | ({"arm": self.cfg.arm} if self.cfg.arm in G2_ARMS else {})

    def load_state_dict(self, state: dict) -> None:
        if state != self.state_dict():
            raise RuntimeError("speaker map changed since the checkpoint")
