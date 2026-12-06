import json

import numpy as np
import torch
from scipy.io.wavfile import write as write_wav

from gradtts_ro.config import G2_ARMS
from gradtts_ro.model import GradTTS
from gradtts_ro.text_processing import (
    cleaned_text_to_sequence,
    create_phonemizer,
    intersperse,
    symbols,
    text_to_phoneme,
)
from gradtts_ro.vocoder import AttrDict, HiFiGAN
from ro_tts_data.speakers import SpeakerMap

# Default model hyperparameters
DEFAULT_CONFIG = {
    "n_spks": 1,
    "spk_emb_dim": 64,
    "n_enc_channels": 192,
    "filter_channels": 768,
    "filter_channels_dp": 256,
    "n_heads": 2,
    "n_enc_layers": 6,
    "enc_kernel": 3,
    "enc_dropout": 0.1,
    "window_size": 4,
    "n_feats": 80,
    "dec_dim": 64,
    "beta_min": 0.05,
    "beta_max": 20.0,
    "pe_scale": 1000,
    "sample_rate": 22050,
    "add_blank": True,
}

# Variant name -> (subfolder, filename) - in the HuggingFace repository
VARIANT_MAP = {
    "base": ("models/swara", "grad-tts-base-1000.pt"),
    "bas-10_15": ("models/bas", "grad-tts-bas-10_15.pt"),
    "bas-10_50": ("models/bas", "grad-tts-bas-10_50.pt"),
    "bas-10_100": ("models/bas", "grad-tts-bas-10_100.pt"),
    "bas-950_15": ("models/bas", "grad-tts-bas-950_15.pt"),
    "bas-950_50": ("models/bas", "grad-tts-bas-950_50.pt"),
    "bas-950_100": ("models/bas", "grad-tts-bas-950_100.pt"),
    "sgs-10_15": ("models/sgs", "grad-tts-sgs-10_15.pt"),
    "sgs-10_50": ("models/sgs", "grad-tts-sgs-10_50.pt"),
    "sgs-10_100": ("models/sgs", "grad-tts-sgs-10_100.pt"),
    "sgs-950_15": ("models/sgs", "grad-tts-sgs-950_15.pt"),
    "sgs-950_50": ("models/sgs", "grad-tts-sgs-950_50.pt"),
    "sgs-950_100": ("models/sgs", "grad-tts-sgs-950_100.pt"),
}

HF_VOCODER_SUBFOLDER = "models/vocoder"
HF_VOCODER_FILENAME = "hifigan_univ_v1"


def to_int16(audio):
    """float audio -> int16 PCM: clipped to [-1, 1], then scaled by 32767, so +1.0 can't wrap to -32768."""
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)


def load_vocoder_state(path, device="cpu"):
    """HiFi-GAN generator weights (``{"generator": ...}`` or a bare state dict), loaded weights-only."""
    state = torch.load(path, map_location=device, weights_only=True)
    return state.get("generator", state)


class GradTTSRomanian:
    """Romanian Grad-TTS text-to-speech pipeline.

    Usage:
        # From HuggingFace Hub
        pipe = GradTTSRomanian.from_pretrained("adrianstanea/Ro-Grad-TTS")

        # From local files
        pipe = GradTTSRomanian.from_local(
            model_path="checkpts/grad-tts-ro.pt",
            vocoder_path="checkpts/hifigan_univ_v1",
            vocoder_config_path="checkpts/hifigan-config.json",
        )

        # Synthesize speech
        audio = pipe("Salut!")
        pipe.save_wav(audio, "output.wav")
    """

    def __init__(self, generator, vocoder, phonemizer, config, device):
        self.generator = generator
        self.vocoder = vocoder
        self.phonemizer = phonemizer
        self.config = config
        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        repo_id="adrianstanea/Ro-Grad-TTS",
        variant="base",
        device=None,
        revision=None,
        cache_dir=None,
    ):
        """Load model from a HuggingFace Hub repository.

        Args:
            repo_id: HuggingFace repository ID.
            variant: Model variant to load. One of:
                "base", "bas-10_100", "bas-950_100", "sgs-10_100", "sgs-950_100".
            device: Device to load model on. Auto-detects if None.
            revision: Git revision (branch/tag/commit) on the HF repo.
            cache_dir: Where to cache downloaded files.
        """
        from huggingface_hub import hf_hub_download

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)

        # Download config
        config_path = hf_hub_download(
            repo_id, "config.json",
            revision=revision, cache_dir=cache_dir,
        )
        with open(config_path) as f:
            config = json.load(f)

        # Download model checkpoint
        if variant not in VARIANT_MAP:
            raise ValueError(
                f"Unknown variant '{variant}'. Choose from: {list(VARIANT_MAP.keys())}"
            )
        subfolder, filename = VARIANT_MAP[variant]
        model_path = hf_hub_download(
            repo_id, filename, subfolder=subfolder,
            revision=revision, cache_dir=cache_dir,
        )

        # Download vocoder
        vocoder_config_path = hf_hub_download(
            repo_id, "hifigan_config.json",
            revision=revision, cache_dir=cache_dir,
        )
        vocoder_path = hf_hub_download(
            repo_id, HF_VOCODER_FILENAME, subfolder=HF_VOCODER_SUBFOLDER,
            revision=revision, cache_dir=cache_dir,
        )

        return cls._build(config, model_path, vocoder_path, vocoder_config_path, device)

    @classmethod
    def from_local(
        cls,
        model_path,
        vocoder_path,
        vocoder_config_path,
        config_path=None,
        device=None,
    ):
        """Load model from local file paths.

        Args:
            model_path: Path to Grad-TTS checkpoint (.pt file).
            vocoder_path: Path to HiFi-GAN vocoder checkpoint.
            vocoder_config_path: Path to HiFi-GAN config JSON.
            config_path: Path to model config JSON. Uses defaults if None.
            device: Device to load model on. Auto-detects if None.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)

        if config_path is not None:
            with open(config_path) as f:
                config = json.load(f)
        else:
            config = dict(DEFAULT_CONFIG)

        return cls._build(config, model_path, vocoder_path, vocoder_config_path, device)

    @classmethod
    def _build(cls, config, model_path, vocoder_path, vocoder_config_path, device):
        """Internal builder: constructs models from config and paths.

        The checkpoint is a bare state dict (the published models) or an engine checkpoint / export
        (``{"model": ...}``). The number of speaker rows is read from the weights, so R1-spk bases
        (16 rows) and their mean-row adaptations (17) load; an adaptation export records its speaker
        map, and synthesis then defaults to the adapted speaker's id (the appended row).

        The decoder objective (G2, ``model.objective``: OT-CFM, sampled with the CFM Euler) is the one the export's
        config records. A bare state dict records none, so it comes from ``config["objective"]`` (None: score
        diffusion, the published models); a round3_g2 engine checkpoint (no config in it) is refused without one. A
        ``config`` objective that contradicts the export's is refused: G2's weights have R1-spk's names and shapes,
        so the wrong objective would load and sample silently.
        """
        state = torch.load(model_path, map_location=device, weights_only=True)
        weights = state.get("model", state)
        n_spks = weights["spk_emb.weight"].shape[0] if "spk_emb.weight" in weights else 1
        speakers = SpeakerMap.from_checkpoint(state)
        default_speaker = None
        if speakers is not None and speakers.adapt_speaker is not None:
            default_speaker = speakers.index[speakers.adapt_speaker]  # the appended mean row
        objective = config.get("objective")
        if isinstance(state.get("config"), dict):  # an engine export: its resolved config
            recorded = state["config"]["model"].get("objective")
            if "objective" in config and objective != recorded:
                raise ValueError(f"config objective {objective!r} contradicts the export's {recorded!r}")
            objective = recorded
        elif (state.get("adapter") or {}).get("arm") in G2_ARMS and objective is None:
            raise ValueError("a round3_g2 engine checkpoint holds no config: load the run's export")
        config = dict(config, n_spks=n_spks, default_speaker=default_speaker, objective=objective)
        # Build Grad-TTS generator
        n_vocab = len(symbols) + 1 if config.get("add_blank", True) else len(symbols)
        generator = GradTTS(
            n_vocab,
            n_spks,
            config.get("spk_emb_dim"),
            config["n_enc_channels"],
            config["filter_channels"],
            config["filter_channels_dp"],
            config["n_heads"],
            config["n_enc_layers"],
            config["enc_kernel"],
            config["enc_dropout"],
            config["window_size"],
            config["n_feats"],
            config["dec_dim"],
            config["beta_min"],
            config["beta_max"],
            config["pe_scale"],
            objective=objective,
        )
        generator.load_state_dict(weights)
        generator = generator.to(device).eval()

        # Build HiFi-GAN vocoder
        with open(vocoder_config_path) as f:
            h = AttrDict(json.load(f))
        vocoder = HiFiGAN(h)
        vocoder.load_state_dict(load_vocoder_state(vocoder_path, device))
        vocoder = vocoder.to(device).eval()
        vocoder.remove_weight_norm()

        # Create phonemizer
        phonemizer = create_phonemizer()

        return cls(generator, vocoder, phonemizer, config, device)

    def __call__(
        self,
        text,
        n_timesteps=50,
        temperature=1.5,
        length_scale=0.91,
        speaker_id=None,
    ):
        """Synthesize speech from text.

        Args:
            text: A string or list of strings to synthesize.
            n_timesteps: Number of diffusion reverse steps.
            temperature: Controls variance of terminal distribution.
            length_scale: Controls speech pace (>1 = slower).
            speaker_id: Speaker id for speaker-id models (R1-spk); None means the adapted speaker of an
                adaptation export. Must be None for models without speaker ids.

        Returns:
            A numpy int16 array (single text) or list of arrays (batch).
        """
        if isinstance(text, str):
            return self._synthesize_one(text, n_timesteps, temperature, length_scale, speaker_id)
        return [
            self._synthesize_one(t, n_timesteps, temperature, length_scale, speaker_id)
            for t in text
        ]

    def _synthesize_one(self, text, n_timesteps, temperature, length_scale, speaker_id):
        """Synthesize a single utterance."""
        # Text to phoneme sequence
        phonemes = text_to_phoneme(text, self.phonemizer)
        seq = cleaned_text_to_sequence(phonemes)
        if self.config.get("add_blank", True):
            seq = intersperse(seq, len(symbols))

        x = torch.LongTensor(seq).to(self.device).unsqueeze(0)
        x_lengths = torch.LongTensor([x.shape[-1]]).to(self.device)

        if speaker_id is None:
            speaker_id = self.config.get("default_speaker")
        n_spks = self.config["n_spks"]
        if n_spks == 1 and speaker_id is not None:
            raise ValueError(f"this model has no speaker input; got speaker_id={speaker_id}")
        if n_spks > 1 and not (speaker_id is not None and 0 <= speaker_id < n_spks):
            raise ValueError(f"this model has {n_spks} speaker rows; got speaker_id={speaker_id}")
        spk = None
        if speaker_id is not None:
            spk = torch.LongTensor([speaker_id]).to(self.device)

        with torch.no_grad():
            _, y_dec, _ = self.generator(
                x, x_lengths,
                n_timesteps=n_timesteps,
                temperature=temperature,
                stoc=False,
                spk=spk,
                length_scale=length_scale,
            )
            audio = self.vocoder(y_dec).cpu().squeeze().numpy()

        return to_int16(audio)

    @property
    def sample_rate(self):
        return self.config.get("sample_rate", 22050)

    def save_wav(self, audio, path):
        """Save audio array to a WAV file.

        Args:
            audio: numpy int16 array from __call__.
            path: Output file path.
        """
        write_wav(path, self.sample_rate, audio)
