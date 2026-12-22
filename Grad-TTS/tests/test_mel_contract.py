"""Mel-contract conformance (research/30 C5; M0-M1 brief, "Mel contract"): the mel extractor the Grad-TTS
data pipeline uses (``data.TextMelDataset.get_mel``, built exactly as ``train_engine.build_dataset``
builds it) on ``mel_contract_probe()``, CPU fp32.

1. Against ``REFERENCE`` (BigVGAN v2 ``meldataset.get_mel_spectrogram`` at the pinned Hub revision), within
   ``CONFORMANCE_ATOL``. The reference code is read from a local Hugging Face cache only (``HF_HUB_CACHE``,
   ``HF_HOME/hub`` or the project cache ``/store/cache/hf/hub``); without it the test is skipped, never
   downloaded.
2. Against the declared ``CONTRACT_V1`` parameters, computed independently here from the contract's own
   field values (not REFERENCE: a check that the pipeline passes the contract's parameters through).
"""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from ro_tts_data.mel_contract import CONFORMANCE_ATOL, CONTRACT_V1, REFERENCE, mel_contract_probe

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
os.environ.pop("GRADTTS_ARM", None)

import train_engine  # noqa: E402

REPO, _, rest = REFERENCE.partition("@")
REVISION = rest.split(":", 1)[0]


@pytest.fixture(scope="module")
def pipeline_mel(tmp_path_factory):
    """The probe through the training data pipeline: a float32 wav read back by load_audio, then get_mel."""
    d = tmp_path_factory.mktemp("probe")
    wav = d / "probe.wav"
    probe = mel_contract_probe()
    sf.write(wav, probe, CONTRACT_V1.sample_rate, subtype="FLOAT")  # lossless for float32
    # a complete ManifestRow (ro_tts_data.contracts): the A6 loader validates every row
    row = {"id": "probe", "speaker": "probe", "audio": str(wav), "audio_source": "original", "text": "probe",
           "text_seen_in_train": False}
    (d / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    cfg = train_engine.load_config(["experiment=round1", f"data.manifest_dir={d}"])
    mel = train_engine.build_dataset(cfg, None).get_mel(str(wav))
    assert mel.dtype == torch.float32 and mel.device.type == "cpu"
    return probe, mel


def _reference_module():
    caches = [os.environ.get("HF_HUB_CACHE"), os.environ.get("HF_HOME") and f"{os.environ['HF_HOME']}/hub"]
    caches += ["/store/cache/hf/hub"]  # project HF_HOME (research/collab/orch-a/04, section 4)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return None, "huggingface_hub is not installed"
    for cache in filter(None, caches):
        try:
            local = snapshot_download(
                REPO, revision=REVISION, allow_patterns=["meldataset.py"], cache_dir=cache, local_files_only=True
            )
        except Exception:  # any miss (not cached, other revision) means "not available offline"
            continue
        path = Path(local) / "meldataset.py"
        if path.exists():
            spec = importlib.util.spec_from_file_location("_bigvgan_meldataset_ref", path)
            module = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(module)
            except ImportError as e:
                return None, f"{path} needs a module this image lacks: {e}"
            return module, None
    return None, f"BigVGAN meldataset.py of {REPO}@{REVISION[:8]} is not in a local HF cache ({caches})"


def test_pipeline_mel_matches_reference(pipeline_mel):
    module, why = _reference_module()
    if module is None:
        pytest.skip(f"REFERENCE not available offline: {why}")
    probe, mel = pipeline_mel
    c = CONTRACT_V1
    h = SimpleNamespace(
        n_fft=c.n_fft,
        num_mels=c.n_mels,
        sampling_rate=c.sample_rate,
        hop_size=c.hop_length,
        win_size=c.win_length,
        fmin=c.fmin,
        fmax=c.fmax,
    )
    ref = module.get_mel_spectrogram(torch.from_numpy(probe).unsqueeze(0), h).squeeze(0)
    assert ref.shape == mel.shape
    assert float((ref - mel).abs().max()) <= CONFORMANCE_ATOL


def test_pipeline_mel_matches_declared_contract(pipeline_mel):
    import librosa

    probe, mel = pipeline_mel
    c = CONTRACT_V1
    assert (c.window, c.center, c.onesided) == ("hann_periodic", False, True)  # what is implemented below
    pad = (c.n_fft - c.hop_length) // 2
    y = torch.nn.functional.pad(torch.from_numpy(probe)[None, None], (pad, pad), mode="reflect")[0]
    spec = torch.stft(
        y,
        c.n_fft,
        hop_length=c.hop_length,
        win_length=c.win_length,
        window=torch.hann_window(c.win_length, periodic=True),
        center=c.center,
        normalized=False,
        onesided=c.onesided,
        return_complex=True,
    )
    mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
    basis = librosa.filters.mel(
        sr=c.sample_rate, n_fft=c.n_fft, n_mels=c.n_mels, fmin=c.fmin, fmax=c.fmax, htk=False, norm="slaney"
    )
    expected = torch.log(torch.clamp(torch.from_numpy(basis).float() @ mag, min=1e-5)).squeeze(0)
    assert expected.shape == mel.shape == (c.n_mels, 1 + (len(probe) + 2 * pad - c.n_fft) // c.hop_length)
    assert float((expected - mel).abs().max()) <= CONFORMANCE_ATOL
    assert np.isfinite(mel.numpy()).all()
