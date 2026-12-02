"""Grad-TTS adapter for the shared training engine (ro_tts_train.Engine, ADR 0017 item 1).

The step is the verified ``train_round1.py`` step: ``compute_loss`` on the decoder crop, the sum of
the duration, prior and diffusion losses, Adam; the engine clips the encoder and decoder gradients
separately (max norm 1 each, ``clip_groups``). tests/test_porting_gate.py checks the two bit for bit.
"""

import torch
from ro_tts_train import TrainAdapter

from gradtts_ro.config import ModelConfig
from gradtts_ro.model import GradTTS


def load_weights(path: str) -> dict:
    """Model weights from an engine/train_round1 checkpoint (``{"model": ...}``) or a bare state dict."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state.get("model", state)


class GradTTSAdapter(TrainAdapter):
    def __init__(self, model: ModelConfig, n_feats: int, n_vocab: int, lr: float, init_from: str | None = None):
        self.cfg, self.n_feats, self.n_vocab, self.lr, self.init_from = model, n_feats, n_vocab, lr, init_from

    def build_model(self) -> GradTTS:
        c = self.cfg
        # single speaker (n_spks=1, no speaker embedding), as in train_round1.py
        model = GradTTS(
            self.n_vocab,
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
            self.n_feats,
            c.dec_dim,
            c.beta_min,
            c.beta_max,
            c.pe_scale,
            n_stress=c.n_stress,
        )
        if self.init_from:  # adaptation: weights only; a resume then overwrites them from its checkpoint
            model.load_state_dict(load_weights(self.init_from))
        return model

    def configure_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        return torch.optim.Adam(model.parameters(), lr=self.lr)

    def training_step(self, model: GradTTS, batch: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dur, prior, diff = model.compute_loss(
            batch["x"],
            batch["x_lengths"],
            batch["y"],
            batch["y_lengths"],
            out_size=self.cfg.out_size,
            stress=batch.get("stress"),
        )
        return dur + prior + diff, {"dur": dur, "prior": prior, "diff": diff}
