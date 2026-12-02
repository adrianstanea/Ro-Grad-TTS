"""Grad-TTS adapter for the shared training engine (ro_tts_train.Engine, ADR 0017 item 1).

The step is the verified ``train_round1.py`` step: ``compute_loss`` on the decoder crop, the sum of
the duration, prior and diffusion losses, Adam; the engine clips the encoder and decoder gradients
separately (max norm 1 each, ``clip_groups``). tests/test_porting_gate.py checks the two bit for bit.
"""

import torch
from ro_tts_train import TrainAdapter

from gradtts_ro.config import TrainConfig
from gradtts_ro.model import GradTTS
from gradtts_ro.text_processing import symbols


def load_weights(path: str) -> dict:
    """Model weights from an engine/train_round1 checkpoint (``{"model": ...}``) or a bare state dict."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state.get("model", state)


class GradTTSAdapter(TrainAdapter):
    def __init__(self, cfg: TrainConfig, init_from: str | None = None):
        self.cfg, self.init_from = cfg, init_from

    def build_model(self) -> GradTTS:
        c = self.cfg.model
        # single speaker (n_spks=1, no speaker embedding), as in train_round1.py
        model = GradTTS(
            len(symbols) + 1,  # + the blank token, id len(symbols)
            1,
            None,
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
            model.load_state_dict(load_weights(self.init_from))
        return model

    def configure_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        return torch.optim.Adam(model.parameters(), lr=self.cfg.optim.lr)

    def training_step(self, model: GradTTS, batch: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dur, prior, diff = model.compute_loss(
            batch["x"],
            batch["x_lengths"],
            batch["y"],
            batch["y_lengths"],
            out_size=self.cfg.model.out_size,
            stress=batch.get("stress"),
        )
        return dur + prior + diff, {"dur": dur, "prior": prior, "diff": diff}
