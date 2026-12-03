"""research/30 C7: the legacy inference pipeline writes int16 without wrap-around and loads the vocoder
weights-only. (The pipeline itself is replaced by ro_tts_infer later; only these two fixes are tested.)"""

import pickle
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from gradtts_ro import pipeline  # noqa: E402


def test_int16_clips_and_never_wraps():
    audio = np.array([1.0, -1.0, 0.0, 0.5, 1.5, -1.5, 1.0000001], dtype=np.float32)
    out = pipeline.to_int16(audio)
    assert out.dtype == np.int16
    # the old (audio * 32768).astype(int16) gave -32768 for +1.0 (wrap-around)
    assert out.tolist() == [32767, -32767, 0, 16383, 32767, -32767, 32767]


def test_vocoder_state_is_loaded_weights_only(tmp_path, monkeypatch):
    weights = {"conv_pre.weight": torch.arange(6.0).reshape(2, 3)}
    for name, payload in (("wrapped.pt", {"generator": weights}), ("bare.pt", weights)):
        torch.save(payload, tmp_path / name)
    calls = []
    real_load = torch.load

    def spy(*args, **kwargs):
        calls.append(kwargs.get("weights_only"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(pipeline.torch, "load", spy)
    for name in ("wrapped.pt", "bare.pt"):
        state = pipeline.load_vocoder_state(tmp_path / name)
        assert state.keys() == weights.keys() and torch.equal(state["conv_pre.weight"], weights["conv_pre.weight"])
    assert calls == [True, True]  # explicit, whatever torch.load's default is in this build
    monkeypatch.undo()
    torch.save({"generator": weights, "extra": Fraction(1, 3)}, tmp_path / "pickled.pt")  # not a weights file
    with pytest.raises(pickle.UnpicklingError):
        pipeline.load_vocoder_state(tmp_path / "pickled.pt")
