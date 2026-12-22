"""Round 1-2 wiring checks on CPU for Grad-TTS: manifest loading, stress batching, S2 embedding.

Run from Grad-TTS/ with the shared frontend on PYTHONPATH and manifests mounted at /store.
"""

import math
import os
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
MANIFEST = Path(os.environ.get("ROUND1_MANIFEST", "/store/manifests/swara1-round1-f30751f/val.jsonl"))
pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="round1 manifest not mounted")

ARMS = {"round1": ("none", 0), "round1_marks": ("marks", 0), "round2_s2": ("factorised", 3)}


def _data(stress_mode, n=2):
    from data import TextMelBatchCollate, TextMelDataset

    ds = TextMelDataset(str(MANIFEST), None, True, stress_mode=stress_mode)
    return ds, TextMelBatchCollate()([ds[i] for i in range(n)])


def _model(n_stress):
    import params as p
    from gradtts_ro.model import GradTTS
    from gradtts_ro.text_processing import symbols

    torch.manual_seed(0)
    return GradTTS(len(symbols) + 1, 1, None, p.n_enc_channels, p.filter_channels, p.filter_channels_dp,
                   p.n_heads, p.n_enc_layers, p.enc_kernel, p.enc_dropout, p.window_size,
                   p.n_feats, p.dec_dim, p.beta_min, p.beta_max, p.pe_scale, n_stress=n_stress)


@pytest.mark.parametrize("arm", list(ARMS))
def test_loss_is_finite(arm):
    import params as p

    mode, n_stress = ARMS[arm]
    _, b = _data(mode)
    model = _model(n_stress)
    losses = model.compute_loss(b["x"], b["x_lengths"], b["y"], b["y_lengths"], out_size=p.out_size, stress=b["stress"])
    assert all(math.isfinite(v.item()) for v in losses)


def test_blank_is_last_symbol_and_baseline_has_no_stress():
    from gradtts_ro.text_processing import symbols

    _, b = _data("none")
    assert int(b["x"][0, 0]) == len(symbols)
    assert int(b["stress"].sum()) == 0
    assert _model(0).encoder.stress_emb is None


def test_s2_starts_identical_to_baseline():
    """The zero-initialised stress table makes S2 at init equal to all-zero stress ids; ``stress=None`` is refused
    (A7 (b), umbrella docs/collab/contract/A7-batch-brief.md: it used to skip the table silently)."""
    _, b = _data("factorised")
    assert int((b["stress"] == 1).sum()) > 0
    enc = _model(3).encoder.eval()
    with torch.no_grad():
        a = enc(b["x"], b["x_lengths"], None, b["stress"])
        c = enc(b["x"], b["x_lengths"], None, torch.zeros_like(b["stress"]))
        with pytest.raises(ValueError, match=r"n_stress > 0\); got stress=None"):
            enc(b["x"], b["x_lengths"], None, None)
    for u, v in zip(a, c):
        assert torch.equal(u, v)


def test_marks_arm_adds_only_mark_tokens():
    none, _ = _data("none")
    marks, _ = _data("marks")
    for i in range(4):
        row = none.filepaths_and_text[i]
        n_marks = sum(row["phonemes"].count(m) for m in "ˈˌ")
        assert marks[i]["x"].shape[-1] - none[i]["x"].shape[-1] == 2 * n_marks
