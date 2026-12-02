"""Grad-TTS adapter for the shared training engine (ro_tts_train.Engine, ADR 0017 item 1).

The step is the verified ``train_round1.py`` step: ``compute_loss`` on the decoder crop, the sum of
the duration, prior and diffusion losses, Adam; the engine clips the encoder and decoder gradients
separately (max norm 1 each, ``clip_groups``). tests/test_porting_gate.py checks the two bit for bit.

R1-spk (``n_spks > 1``, ADR 0019 D2): the upstream speaker embedding conditions the encoder, ``proj_m``,
the duration predictor and the decoder, unchanged. An adaptation appends one embedding row, the mean
of the base's trained rows, for the adaptation speaker (research/collab/orch-a/10, "Adaptation protocol").
"""

import torch
from ro_tts_train import TrainAdapter

from gradtts_ro.config import TrainConfig
from gradtts_ro.model import GradTTS
from gradtts_ro.speakers import SpeakerMap
from gradtts_ro.text_processing import symbols


def load_weights(path: str) -> dict:
    """Model weights from an engine/train_round1 checkpoint (``{"model": ...}``) or a bare state dict."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state.get("model", state)


def with_mean_row(weights: dict, speakers: SpeakerMap) -> dict:
    """The base weights with the adaptation speaker's row appended: the mean of the trained rows."""
    rows = weights["spk_emb.weight"]
    if rows.shape[0] != len(speakers.speakers):
        raise ValueError(f"base speaker embedding has {rows.shape[0]} rows, its map {len(speakers.speakers)}")
    return weights | {"spk_emb.weight": torch.cat([rows, rows.mean(0, keepdim=True)])}


class GradTTSAdapter(TrainAdapter):
    def __init__(self, cfg: TrainConfig, init_from: str | None = None, speakers: SpeakerMap | None = None):
        if (speakers is None) != (cfg.model.n_spks == 1):
            raise ValueError(f"n_spks={cfg.model.n_spks} needs {'no ' if cfg.model.n_spks == 1 else 'a '}speaker map")
        self.cfg, self.init_from, self.speakers = cfg, init_from, speakers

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
        )
        if self.init_from:  # adaptation: weights only, fresh optimizer
            weights = load_weights(self.init_from)
            if self.speakers is not None and self.speakers.adapt_speaker is not None:
                weights = with_mean_row(weights, self.speakers)
            model.load_state_dict(weights)
        return model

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
        return dur + prior + diff, {"dur": dur, "prior": prior, "diff": diff}

    def state_dict(self) -> dict:
        """The speaker map, in every checkpoint (empty for the arms without speaker ids)."""
        return self.speakers.state() if self.speakers else {}

    def load_state_dict(self, state: dict) -> None:
        if state != self.state_dict():
            raise RuntimeError("speaker map changed since the checkpoint")
