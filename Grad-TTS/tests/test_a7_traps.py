"""A7 latent traps (docs/collab/contract/A7-batch-brief.md §2), gates-first: red at the pre-change commit, green after.

(b) an encoder with ``n_stress > 0`` refuses ``stress=None``; (g) ``Diffusion`` passes ``n_feats`` to its estimator.
Each fix is a no-op for every registered arm: the pinned digests below were taken at the pre-change code and must not
move. (d) (``MultiHeadAttention`` keeping no attention map) is dropped (A7 ruling "bitwise or drop"): eager values were
unchanged, but under compile it changed the encoder's trajectory from step 2 (OPEN_QUESTIONS #7, 2026-12-23;
tests/test_a6_compiled_trajectory.py), so the module keeps the map as at Round 1.
"""
import hashlib
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gradtts_ro.model.text_encoder import MultiHeadAttention, TextEncoder  # noqa: E402


def _encoder(n_stress):
    torch.manual_seed(0)
    return TextEncoder(n_vocab=20, n_feats=80, n_channels=32, filter_channels=64, filter_channels_dp=32, n_heads=2,
                       n_layers=2, kernel_size=3, p_dropout=0.0, window_size=4, n_stress=n_stress).eval()


def _batch():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 20, (2, 7), generator=g), torch.tensor([7, 5]), torch.randint(0, 4, (2, 7), generator=g)


def _sha(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


# (b)
def test_stress_encoder_refuses_missing_stress():
    x, lengths, _ = _batch()
    with pytest.raises(ValueError, match="stress"):
        _encoder(4)(x, lengths, stress=None)


def test_no_stress_encoder_still_takes_none():
    x, lengths, _ = _batch()
    _encoder(0)(x, lengths, stress=None)


# (b): the values every path computes are unchanged (digests taken at the pre-change code)
OUT_SHA = {0: "2dbb19378fc5805412a5ffce5b71a1acc0eeaf4704035348dc093048536caf74", 4: "890c1c38224d619f563cb9251f6ade6dccc6ec4277e0dc83fcb5acc894b4880e"}


@pytest.mark.parametrize("n_stress", [0, 4])
def test_encoder_outputs_unchanged(n_stress):
    x, lengths, stress = _batch()
    with torch.no_grad():
        out = _encoder(n_stress)(x, lengths, stress=stress if n_stress else None)
    assert _sha(*out) == OUT_SHA[n_stress]


# (d) dropped: the attention map is kept, as at Round 1 (3e4cf75)
def test_attention_keeps_its_map_as_round1():
    x, lengths, _ = _batch()
    enc = _encoder(0)
    with torch.no_grad():
        enc(x, lengths)
    mhas = [m for m in enc.modules() if isinstance(m, MultiHeadAttention)]
    assert mhas and all(isinstance(m.attn, torch.Tensor) for m in mhas)


# (g)
def test_diffusion_passes_n_feats_to_estimator():
    from gradtts_ro.model.diffusion import Diffusion

    torch.manual_seed(0)
    d = Diffusion(n_feats=64, dim=8, n_spks=2, spk_emb_dim=16)
    assert d.estimator.spk_mlp[-1].out_features == 64


def test_diffusion_init_unchanged_at_80():
    from gradtts_ro.model.diffusion import Diffusion

    torch.manual_seed(0)
    d = Diffusion(n_feats=80, dim=8, n_spks=2, spk_emb_dim=16)
    assert _sha(*d.state_dict().values()) == "6b9853c15b89d593c56af51e069b3a174520fcee637d7a233164a5c68c2112fa"
