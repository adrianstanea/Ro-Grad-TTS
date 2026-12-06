"""Grad-TTS synthesis backend for ``ro_tts_infer`` (M4b; the ``SynthBackend`` protocol of ro_tts_infer 0858e58).

``load`` reads a contract-tier export (``ro_tts.export/1``, written by ``ro_tts_train.Engine`` with
:meth:`gradtts_ro.adapter.GradTTSAdapter.export_state`) and rebuilds the model through the fork's own
``TrainConfig`` and adapter, ``strict=True``, in eval mode. ``synthesise`` runs one item at a time:

- text: ``ro_tts_frontend.normalize`` -> ``RomanianPhonemizer`` -> ``encode(stress_mode, add_blank,
  blank_id=len(symbols))``, exactly the manifest phonemes (``ro_tts_data.manifest``) and ``data.py``'s
  ``TextMelDataset.get_pair`` that training used;
- S2 stress (``factorised``): an export trained on A4′ labels (research/26 A4 and A15; ``frontend.stress_labeller``)
  gets its stress ids (0-3, 3 unknown) from the A4′ labeller run on the item text
  (``ro_tts_frontend.s2_labels.encode_labelled``), as the training data path took them from the sidecar; the tokens
  are ``encode``'s. New text has no sidecar row, so the backend needs the labeller itself (RoLEX only, no tagger):
  ``GradTTSBackend(stress_labeller=StressLabeller(RoLex, phonemizer=RomanianPhonemizer()))``, and ``load``
  refuses such an export without one, with one whose header differs from the export's (labeller id, rule, RoLEX
  sha256, espeak-ng version, a4p-words, ro_canon, frontend), or whose 4 stress ids don't fit the model's
  ``n_stress``. An export without ``stress_labeller`` (the tests' ``espeak_legacy`` hatch) keeps espeak-ng's marks
  split off by ``split_stress`` and refuses a labeller.
  Such a hatch export (its config sets ``data.stress_labels_source``) is refused unless the backend is built with
  ``GradTTSBackend(allow_legacy_stress=True)``, for tests and gates only: no evaluation may score a model trained
  on espeak-ng's stress as an S2 model. Interface gap: ``ro_tts_infer``'s ``Export`` doesn't carry
  ``frontend.stress_labeller``, so ``load`` reads it from the export file itself (memory-mapped);
- S5 stress (an export whose config sets ``model.dp_stress``, research/35 §2): the stress ids come from exactly the
  S2 sources (the A4′ labeller, the oracle on override targets, or the hatch's espeak-ng marks with
  ``allow_legacy_stress``) and go to the duration predictor only: ``GradTTS`` routes them there and gives the encoder
  none. An S5 item without one stress id per token is refused (ValueError), and the model itself refuses an S5
  forward without ids. Every other export's call is unchanged;
- H2.1 oracle stress (``SynthItem.stress_override``): the phonemes go through
  ``ro_tts_frontend.oracle.stress_override_phonemes`` before ``encode``, which moves the target words' primary
  marks (``marks``: the ˈ tokens move; ``factorised``: the stress ids move) and refuses an item it can't place,
  and any override on a ``none`` export. Without an override the phonemes are passed through untouched. On an
  A4′-labelled export the target words keep the oracle's stress and every other word gets its label (an ambiguous
  or OOV non-target word gets the unknown id);
- per-item refusals: an item whose speaker the export lacks (a foreign or out-of-range ``speaker_id``, an
  unknown ``speaker`` code, a code that disagrees with ``speaker_id``, any speaker on a single-speaker export)
  or whose stress override the oracle refuses (``StressOverrideRefused``) raises
  ``ro_tts_infer.backend.ItemRefused``, which ``run_request`` records under ``refused`` before carrying on
  with the next item. Each item is validated in full (speaker row, encoding) before it is synthesised, so a
  refused item leaves no output; for a list, the items before it have already been yielded. Anything else
  (sampling the backend can't honour, a missing speaker on a speaker-id export, a bug) is not a refusal and
  aborts the request;
- noise: a ``torch.Generator`` seeded with ``item_seed(sampling.seed, item_id)``, drawn on the CPU in float32
  (``GradTTS.forward(generator=...)``); the global RNG is never used, and the model is built under
  ``torch.random.fork_rng`` so ``load`` leaves it untouched too;
- sampler (``SamplingSpec.solver``): ``native``/``euler`` is the reverse probability-flow ODE with Euler steps
  (``stoc=False``), ``nfe`` = ``n_timesteps``, unchanged; ``dpmpp_2m``/``dpmpp_3m`` (DPM-Solver++ multistep) and
  ``ml_sde`` (Popov et al.'s maximum-likelihood SDE solver) are G1's fast samplers (``gradtts_ro.model.samplers``,
  research/35 §3), with ``nfe`` model calls from t = 1 to 1e-3. Every solver starts from the same ``z``:
  ``temperature`` divides the terminal noise, ``z = mu_y + eps / temperature`` (upstream Grad-TTS), eps from the
  item's generator; ML-SDE draws its per-step noise from that generator too. ``length_scale`` is 1, as in training.
  A G2 export (its config sets ``model.objective``, docs/collab/contract/G2-brief.md) samples with ``native``/``euler``
  only, both the CFM forward Euler from the same ``z``; the G1 solvers are refused (``check_objective_solver``, a
  ValueError that aborts the request) before the model is called;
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
from gradtts_ro.model import samplers
from gradtts_ro.text_processing import symbols
from ro_tts_frontend import FRONTEND_VERSION, RomanianPhonemizer, encode, normalize
from ro_tts_frontend.oracle import StressOverrideRefused, stress_override_phonemes
from ro_tts_frontend.s2_labels import A4_RULE, StressLabeller, encode_labelled
from ro_tts_infer.backend import ItemRefused, item_seed
from ro_tts_infer.contracts import SamplingSpec, StressTarget, SynthItem, SynthOutput
from ro_tts_infer.export import Export, read_export

SUPPORTED_FRONTEND = (FRONTEND_NAME, "ro-frontend-1")
STRESS_MODES = frozenset({"none", "marks", "factorised"})
# native = euler = the upstream sampler (Euler steps, stoc=False); the others: G1 (gradtts_ro.model.samplers)
SOLVERS = frozenset({"native", "euler", *samplers.SOLVERS})
SPEAKER_STATE_KEYS = ("speaker_map", "speaker_map_sha256")  # train_engine.py adds them to the resolved config


def check_sampling(sampling: SamplingSpec) -> None:
    """Refuse what this sampler can't honour, instead of silently ignoring it."""
    if sampling.solver not in SOLVERS:
        raise ValueError(f"solver {sampling.solver!r} is not supported; Grad-TTS samples with {sorted(SOLVERS)}")
    if sampling.nfe is None:
        raise ValueError("Grad-TTS needs an explicit nfe (n_timesteps)")
    if sampling.nfe < (least := samplers.min_nfe(sampling.solver)):
        raise ValueError(f"solver {sampling.solver} needs nfe >= {least}; got {sampling.nfe}")
    if sampling.temperature is None or sampling.temperature <= 0:
        raise ValueError(f"Grad-TTS divides the noise by temperature: it must be > 0, got {sampling.temperature}")
    unused = [k for k in ("cfg_strength", "sway_coef", "top_k", "top_p") if getattr(sampling, k) is not None]
    if unused:
        raise ValueError(f"Grad-TTS has no {sorted(unused)}")


def check_objective_solver(cfg: TrainConfig, sampling: SamplingSpec) -> None:
    """G2: a ``model.objective`` (OT-CFM) export samples with native/euler (the CFM Euler) only; the G1 solvers
    integrate the VP-SDE's score, which it doesn't learn. Every other export takes every solver."""
    if cfg.model.objective is not None and sampling.solver not in ("native", "euler"):
        raise ValueError(
            f"solver {sampling.solver!r} is a score-diffusion solver (G1); a model.objective "
            f"{cfg.model.objective.name} export samples with native/euler only"
        )


def speaker_row(export: Export, item: SynthItem) -> int | None:
    """The embedding row for ``item``: None for a single-speaker export, else a valid row (``speaker_id``, or the
    row of ``speaker``). ``ItemRefused`` for a speaker the export can't honour: any speaker on a single-speaker
    export, a ``speaker_id`` that isn't a row, a ``speaker`` code the export lacks, or a code that disagrees with
    ``speaker_id``. A speaker-id export given neither is a malformed request (ValueError), not a refusal."""
    if export.n_spks <= 1:
        if item.speaker_id is not None or item.speaker is not None:
            got = f"{item.speaker_id!r}/{item.speaker!r}"
            raise ItemRefused(f"{item.item_id}: this export has no speaker ids; got speaker_id/speaker {got}")
        return None
    row = item.speaker_id
    if row is None:
        if item.speaker is None:
            raise ValueError(f"{item.item_id}: a speaker-id export needs speaker_id or speaker")
        return _code_row(export, item)
    if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < export.n_spks:
        raise ItemRefused(f"{item.item_id}: speaker_id {row!r} is not a row of this export (n_spks={export.n_spks})")
    if item.speaker is not None and (code_row := _code_row(export, item)) != row:
        raise ItemRefused(f"{item.item_id}: speaker {item.speaker!r} is row {code_row}, not speaker_id {row}")
    return row


def export_stress_labeller(path: Path) -> dict | None:
    """``frontend.stress_labeller`` of an export file (None if absent). ``read_export`` doesn't carry it, so the
    file is opened again, memory-mapped: the weights aren't read."""
    raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return (raw.get("frontend") or {}).get("stress_labeller")


def check_stress_labeller(cfg: TrainConfig, meta: dict | None, labeller: StressLabeller | None) -> bool:
    """Whether the export is A4′-labelled; refuses an export whose config and ``frontend.stress_labeller``
    disagree, a labelled export without a matching labeller (or one whose stress ids don't fit
    ``model.n_stress_ids``: S2's ``n_stress``, S5's ``dp_stress.n``), and a labeller for an export that has none."""
    want = cfg.data.stress_labels
    if (want is None) != (meta is None):
        raise ValueError("the export's frontend.stress_labeller and its config's data.stress_labels disagree")
    if meta is None:
        if labeller is not None:
            raise ValueError("this export was not trained on A4′ stress labels; don't pass a stress_labeller")
        return False
    if meta.get("sha256") != want.sha256:
        raise ValueError(f"stress_labeller sha256 {meta.get('sha256')!r} != the config's sidecar {want.sha256}")
    if labeller is None:
        raise ValueError(
            "this export's stress ids come from the A4′ labeller (research/26 A4 and A15; frontend.stress_labeller id "
            f"{meta.get('id')!r}): construct GradTTSBackend(stress_labeller=StressLabeller(<RoLEX>, "
            "phonemizer=RomanianPhonemizer())) with the RoLEX file it was trained with (interface gap: ro_tts_infer "
            "has no labeller source)"
        )
    labeller.check_export(meta)
    labeller.check_n_stress(cfg.model.n_stress_ids)  # S5: dp_stress.n (its n_stress is 0)
    return True


def check_legacy_stress(cfg: TrainConfig, allow: bool) -> None:
    """Refuse an export trained through the ``espeak_legacy`` hatch (``data.stress_labels_source`` set: factorised
    stress from espeak-ng's own marks, not the A4′ labels) unless ``allow`` (tests and gates only)."""
    source = cfg.data.stress_labels_source
    if source is not None and not allow:
        raise ValueError(
            f"this export was trained through the tests-only data.stress_labels_source={source} hatch (espeak-ng's "
            "stress, not the A4′ labels): refused for evaluation; pass GradTTSBackend(allow_legacy_stress=True) in "
            f"tests and gates only. {A4_RULE}"
        )


def _code_row(export: Export, item: SynthItem) -> int:
    try:
        return export.speaker_row(item.speaker)
    except KeyError as exc:  # a code the export lacks
        raise ItemRefused(f"{item.item_id}: {exc.args[0]}") from exc


class GradTTSBackend:
    name = "gradtts"
    output = "mel"
    native_sr = 22050

    def __init__(self, stress_labeller: StressLabeller | None = None, *, allow_legacy_stress: bool = False) -> None:
        """``stress_labeller``: the A4′ labeller an export trained on A4′ stress labels needs (module docstring);
        ``allow_legacy_stress``: tests and gates only, accept an export trained through the ``espeak_legacy``
        hatch (``data.stress_labels_source``), which ``load`` refuses otherwise."""
        self.stress_labeller = stress_labeller
        self.allow_legacy_stress = allow_legacy_stress
        self._labelled = False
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
        check_legacy_stress(cfg, self.allow_legacy_stress)
        labelled = check_stress_labeller(cfg, export_stress_labeller(Path(export)), self.stress_labeller)
        with torch.random.fork_rng(devices=[]):  # module init draws from the global RNG; restore it after
            model = GradTTSAdapter(cfg, exp.speaker_map).build_model()
        model.load_state_dict(exp.state_dict, strict=True)
        n_rows = model.spk_emb.num_embeddings if exp.n_spks > 1 else 1
        if n_rows != exp.n_spks:
            raise ValueError(f"the model has {n_rows} speaker rows, the export says n_spks={exp.n_spks}")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.export, self.cfg, self._labelled = exp, cfg, labelled
        self._phonemizer = RomanianPhonemizer()

    def encode(self, text: str, stress_override: Sequence[StressTarget] | None = None) -> tuple[list[int], list[int]]:
        """Token and stress ids for ``text``, as the training data path builds them from the manifest; with
        ``stress_override``, the H2.1 oracle stress of the target words (``StressOverrideRefused`` if it can't be
        placed)."""
        phonemes = self._phonemizer([normalize(text)])[0]
        mode, add_blank = self.export.stress_mode, self.cfg.data.add_blank
        phonemes = stress_override_phonemes(text, phonemes, stress_override, mode, phonemize=self._phonemizer)
        if self._labelled:  # S2 on A4′ labels: the labeller's stress, the oracle's on override targets
            labels = self.stress_labeller.labels(text)
            enc = encode_labelled(
                text, phonemes, labels, targets=stress_override, add_blank=add_blank, blank_id=len(symbols)
            )
        else:
            enc = encode(phonemes, text, stress_mode=mode, add_blank=add_blank, blank_id=len(symbols))
        return enc.tokens, enc.stress

    def synthesise(self, items: Sequence[SynthItem], sampling: SamplingSpec) -> Iterator[SynthOutput]:
        if self.model is None:
            raise RuntimeError("load() an export first")
        check_sampling(sampling)
        for item in items:  # each item is validated in full before it is synthesised
            row, enc = self._prepare(item)
            yield self._one(item, row, enc, sampling)

    def _prepare(self, item: SynthItem) -> tuple[int | None, tuple[list[int], list[int]]]:
        """The item's speaker row and encoding; ``ItemRefused`` if the item is deliberately refused."""
        row = speaker_row(self.export, item)
        try:
            enc = self.encode(item.text, item.stress_override)
        except StressOverrideRefused as exc:
            raise ItemRefused(str(exc)) from exc
        return row, enc

    def _one(
        self, item: SynthItem, row: int | None, enc: tuple[list[int], list[int]], sampling: SamplingSpec
    ) -> SynthOutput:
        tokens, stress = enc
        check_objective_solver(self.cfg, sampling)  # G2: before the model is called, for every item
        if not tokens:
            return SynthOutput(item.item_id, np.zeros((80, 0), np.float32), None, 0, failure="empty")
        if self.cfg.model.dp_stress is not None and (stress is None or len(stress) != len(tokens)):
            raise ValueError(
                f"{item.item_id}: an S5 export (model.dp_stress) needs one stress id per token for its duration "
                f"predictor; got {None if stress is None else len(stress)} for {len(tokens)} tokens"
            )
        x = torch.tensor([tokens], dtype=torch.long, device=self.device)
        x_lengths = torch.tensor([len(tokens)], dtype=torch.long, device=self.device)
        s = torch.tensor([stress], dtype=torch.long, device=self.device)
        spk = None if row is None else torch.tensor([row], dtype=torch.long, device=self.device)
        generator = torch.Generator().manual_seed(item_seed(sampling.seed, item.item_id))
        solver = "euler" if sampling.solver == "native" else sampling.solver
        _, y_dec, attn = self.model(
            x, x_lengths, n_timesteps=sampling.nfe, temperature=sampling.temperature, stoc=False, spk=spk,
            length_scale=1.0, stress=s, generator=generator, solver=solver,
        )  # fmt: skip
        mel = np.ascontiguousarray(y_dec[0].detach().to("cpu", torch.float32).numpy())
        # the only model signal: no frame was aligned to any token (zero duration sum)
        failure = "empty" if float(attn.sum()) == 0 else None
        return SynthOutput(item.item_id, mel, None, int(mel.shape[1]), failure=failure)
