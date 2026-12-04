"""Grad-TTS synthesis backend for ``ro_tts_infer`` (M4b; the ``SynthBackend`` protocol of ro_tts_infer 0858e58).

``load`` reads a contract-tier export (``ro_tts.export/1``, written by ``ro_tts_train.Engine`` with
:meth:`gradtts_ro.adapter.GradTTSAdapter.export_state`) and rebuilds the model through the fork's own
``TrainConfig`` and adapter, ``strict=True``, in eval mode. ``synthesise`` runs one item at a time:

- text: ``ro_tts_frontend.normalize`` -> ``RomanianPhonemizer`` -> ``encode(stress_mode, add_blank,
  blank_id=len(symbols))``, exactly the manifest phonemes (``ro_tts_data.manifest``) and ``data.py``'s
  ``TextMelDataset.get_pair`` that training used. ``factorised`` stress ids are espeak-ng's marks split off by
  ``split_stress``, as the ``round2_s2`` data path computes them (no external stress labels);
- H2.1 oracle stress (``SynthItem.stress_override``): the phonemes go through
  ``ro_tts_frontend.oracle.stress_override_phonemes`` before ``encode``, which moves the target words' primary
  marks (``marks``: the ˈ tokens move; ``factorised``: the stress ids move) and refuses an item it can't place,
  and any override on a ``none`` export. Every item is encoded, and so validated, before any is synthesised.
  Without an override the phonemes are passed through untouched;
- noise: a ``torch.Generator`` seeded with ``item_seed(sampling.seed, item_id)``, drawn on the CPU in float32
  (``GradTTS.forward(generator=...)``); the global RNG is never used, and the model is built under
  ``torch.random.fork_rng`` so ``load`` leaves it untouched too;
- sampler: the reverse probability-flow ODE with Euler steps (``stoc=False``), ``nfe`` = ``n_timesteps``;
  ``temperature`` divides the terminal noise, ``z = mu_y + eps / temperature`` (upstream Grad-TTS);
  ``length_scale`` is 1, as in training;
- output: the decoder mel, float32 ``(80, T)``. Grad-TTS trains on the contract log-mels as they are
  (``mel_normalisation`` kind ``none``; tests/test_mel_contract.py checks the training extractor against
  ``CONTRACT_V1``), so nothing is undone.
"""

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch

from gradtts_ro.adapter import FRONTEND_NAME, GradTTSAdapter
from gradtts_ro.config import TrainConfig
from gradtts_ro.text_processing import symbols
from ro_tts_frontend import FRONTEND_VERSION, RomanianPhonemizer, encode, normalize
from ro_tts_frontend.oracle import stress_override_phonemes
from ro_tts_infer.backend import item_seed
from ro_tts_infer.contracts import SamplingSpec, StressTarget, SynthItem, SynthOutput
from ro_tts_infer.export import Export, read_export

SUPPORTED_FRONTEND = (FRONTEND_NAME, "ro-frontend-1")
STRESS_MODES = frozenset({"none", "marks", "factorised"})
SOLVERS = frozenset({"native", "euler"})  # native = the upstream sampler: Euler steps, stoc=False
SPEAKER_STATE_KEYS = ("speaker_map", "speaker_map_sha256")  # train_engine.py adds them to the resolved config


def check_sampling(sampling: SamplingSpec) -> None:
    """Refuse what this sampler can't honour, instead of silently ignoring it."""
    if sampling.solver not in SOLVERS:
        raise ValueError(f"Grad-TTS samples with Euler steps (stoc=False); solver {sampling.solver!r} is not supported")
    if sampling.nfe is None:
        raise ValueError("Grad-TTS needs an explicit nfe (n_timesteps)")
    if sampling.temperature is None or sampling.temperature <= 0:
        raise ValueError(f"Grad-TTS divides the noise by temperature: it must be > 0, got {sampling.temperature}")
    unused = [k for k in ("cfg_strength", "sway_coef", "top_k", "top_p") if getattr(sampling, k) is not None]
    if unused:
        raise ValueError(f"Grad-TTS has no {sorted(unused)}")


def speaker_row(export: Export, item: SynthItem) -> int | None:
    """The embedding row for ``item``: None for a single-speaker export (any speaker is refused), else a valid
    row (``speaker_id``, or the row of ``speaker``); a ``speaker`` code must agree with ``speaker_id``."""
    if export.n_spks <= 1:
        if item.speaker_id is not None or item.speaker is not None:
            got = f"{item.speaker_id!r}/{item.speaker!r}"
            raise ValueError(f"{item.item_id}: this export has no speaker ids; got speaker_id/speaker {got}")
        return None
    row = item.speaker_id
    if row is None:
        if item.speaker is None:
            raise ValueError(f"{item.item_id}: a speaker-id export needs speaker_id or speaker")
        return export.speaker_row(item.speaker)  # KeyError for a code the export lacks
    if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < export.n_spks:
        raise IndexError(f"{item.item_id}: speaker_id {row!r} is not a row of this export (n_spks={export.n_spks})")
    if item.speaker is not None and export.speaker_row(item.speaker) != row:
        code_row = export.speaker_row(item.speaker)
        raise ValueError(f"{item.item_id}: speaker {item.speaker!r} is row {code_row}, not speaker_id {row}")
    return row


class GradTTSBackend:
    name = "gradtts"
    output = "mel"
    native_sr = 22050

    def __init__(self) -> None:
        self.export: Export | None = None
        self.cfg: TrainConfig | None = None
        self.model = None
        self.device = torch.device("cpu")
        self._phonemizer = None

    def load(self, export: Path | None, *, device: str, dtype: str) -> None:
        if export is None:
            raise ValueError("Grad-TTS synthesises from an export; got None")
        if dtype != "float32":
            raise ValueError(f"Grad-TTS trains and samples in fp32 (MAS, VP-SDE); dtype {dtype!r} is not supported")
        exp = read_export(Path(export))  # format, frontend name, mel contract, speaker map consistency
        if (FRONTEND_NAME, exp.frontend_version) != SUPPORTED_FRONTEND or FRONTEND_VERSION != exp.frontend_version:
            raise ValueError(
                f"export frontend {exp.frontend_version!r} (installed {FRONTEND_VERSION!r}); this backend reproduces "
                f"{SUPPORTED_FRONTEND[1]!r} only"
            )
        if exp.stress_mode not in STRESS_MODES:
            raise ValueError(f"unknown stress_mode {exp.stress_mode!r}")
        if exp.mel_normalisation.kind != "none":
            raise ValueError(f"Grad-TTS exports carry contract mels (kind none), got {exp.mel_normalisation.kind!r}")
        config = {k: v for k, v in exp.config.items() if k not in SPEAKER_STATE_KEYS}
        cfg = TrainConfig.model_validate(config)  # extra="forbid": a config this fork doesn't know is refused
        if cfg.data.stress_mode != exp.stress_mode:
            raise ValueError(f"config stress_mode {cfg.data.stress_mode!r} != export {exp.stress_mode!r}")
        with torch.random.fork_rng(devices=[]):  # module init draws from the global RNG; restore it after
            model = GradTTSAdapter(cfg, exp.speaker_map).build_model()
        model.load_state_dict(exp.state_dict, strict=True)
        n_rows = model.spk_emb.num_embeddings if exp.n_spks > 1 else 1
        if n_rows != exp.n_spks:
            raise ValueError(f"the model has {n_rows} speaker rows, the export says n_spks={exp.n_spks}")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.export, self.cfg = exp, cfg
        self._phonemizer = RomanianPhonemizer()

    def encode(self, text: str, stress_override: Sequence[StressTarget] | None = None) -> tuple[list[int], list[int]]:
        """Token and stress ids for ``text``, as the training data path builds them from the manifest; with
        ``stress_override``, the H2.1 oracle stress of the target words (ValueError if it can't be placed)."""
        phonemes = self._phonemizer([normalize(text)])[0]
        mode, add_blank = self.export.stress_mode, self.cfg.data.add_blank
        phonemes = stress_override_phonemes(text, phonemes, stress_override, mode, phonemize=self._phonemizer)
        enc = encode(phonemes, text, stress_mode=mode, add_blank=add_blank, blank_id=len(symbols))
        return enc.tokens, enc.stress

    def synthesise(self, items: Sequence[SynthItem], sampling: SamplingSpec) -> Iterator[SynthOutput]:
        if self.model is None:
            raise RuntimeError("load() an export first")
        check_sampling(sampling)
        # refuse a bad item (speaker, stress override) before synthesising any
        rows = [speaker_row(self.export, it) for it in items]
        encoded = [self.encode(it.text, it.stress_override) for it in items]
        for item, row, enc in zip(items, rows, encoded, strict=True):
            yield self._one(item, row, enc, sampling)

    def _one(
        self, item: SynthItem, row: int | None, enc: tuple[list[int], list[int]], sampling: SamplingSpec
    ) -> SynthOutput:
        tokens, stress = enc
        if not tokens:
            return SynthOutput(item.item_id, np.zeros((80, 0), np.float32), None, 0, failure="empty")
        x = torch.tensor([tokens], dtype=torch.long, device=self.device)
        x_lengths = torch.tensor([len(tokens)], dtype=torch.long, device=self.device)
        s = torch.tensor([stress], dtype=torch.long, device=self.device)
        spk = None if row is None else torch.tensor([row], dtype=torch.long, device=self.device)
        generator = torch.Generator().manual_seed(item_seed(sampling.seed, item.item_id))
        _, y_dec, attn = self.model(
            x, x_lengths, n_timesteps=sampling.nfe, temperature=sampling.temperature, stoc=False, spk=spk,
            length_scale=1.0, stress=s, generator=generator,
        )  # fmt: skip
        mel = np.ascontiguousarray(y_dec[0].detach().to("cpu", torch.float32).numpy())
        # the only model signal: no frame was aligned to any token (zero duration sum)
        failure = "empty" if float(attn.sum()) == 0 else None
        return SynthOutput(item.item_id, mel, None, int(mel.shape[1]), failure=failure)
