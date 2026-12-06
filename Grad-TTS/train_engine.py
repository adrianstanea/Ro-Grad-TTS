"""Grad-TTS training on the shared accelerate engine (ro_tts_train.Engine; ADR 0017, ADR 0013).

    python train_engine.py experiment=round1 seed=1  # round1|round1_marks|round2_s2|round1_spk|round2_s5|round3_g2
    python train_engine.py experiment=round1 seed=1 compile=eager # no torch.compile (tests, porting gate)
    python train_engine.py experiment=round1 adapt=bas_10 engine.init_from=/store/runs/.../exports/step-*.pt
    python train_engine.py experiment=round1 adapt=bas_10 engine.init_from=<finished base run dir> \
        engine.init_from_sha256=<sha256 of its final export>

Run-level overrides (the same keys as Matcha, none needs a "+"): seed, adapt, engine.run_dir, engine.run_uid,
engine.max_steps, engine.max_gpu_hours, engine.export_steps, and with adapt=<set> engine.init_from and
engine.init_from_sha256.

Hydra composes configs/train.yaml, then gradtts_ro.config.TrainConfig validates the resolved tree
(unknown keys refused). The run resumes automatically from engine.run_dir; the resolved config and
the run identity go to MLflow (one run per run directory) and to run_dir/config.json.
The engine (M0-M1) does the run plumbing: the resolved config (``resolved_config``), weight exports at
``engine.export_steps`` and the final step (run_dir/exports/), and the adaptation base
(``engine.init_from``: pinned at run_dir/init_from.pt, refused by ``GradTTSAdapter.check_init``,
loaded by ``GradTTSAdapter.init_weights``; its sha256 is the identity's ``init_from_sha256``).
S2 (round2_s2 = R1-spk plus stress ids, research/26 §3.1; A4 and A15): the speaker map as for round1_spk, and
``data.stress_labels={sidecar:'<path>',sha256:'<hex>'}`` names the A4′ labeller sidecar; the dataset reads it
once (sha256 and the 4 stress ids against ``model.n_stress_ids`` checked) and takes each utterance's stress ids from
its labels. S5 (round2_s5 = R1-spk plus stress ids into the duration predictor only, research/35 §2) reads the same
sidecar; its ids fit the DP embedding (``dp_stress.n``), not ``n_stress`` (0).
This replaces params.py/GRADTTS_ARM and train_round1.py for the Round arms; train_round1.py is kept
only as the reference of the porting gate (tests/test_porting_gate.py).
"""

import os
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from ro_tts_data.speakers import SpeakerMap, manifest_speakers
from ro_tts_frontend.s2_labels import StressLabelStore
from ro_tts_train import Engine, resolve_init, run_identity
from ro_tts_train.init_from import INIT_FILE, INIT_META

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import TextMelBatchCollate, TextMelDataset  # noqa: E402
from gradtts_ro.adapter import GradTTSAdapter  # noqa: E402
from gradtts_ro.config import SPEAKER_ARMS, TrainConfig  # noqa: E402

CONFIG_DIR = HERE / "configs"


def base_speaker_map(cfg: TrainConfig) -> SpeakerMap | None:
    """R1-spk adaptation: the base's speaker map, which the adaptation map extends. Read from the copy
    the engine pinned once there is one (the base may have rotated away since), else from
    ``engine.init_from``. Nothing is read (None) for the other runs."""
    if cfg.adapt is None or cfg.arm not in SPEAKER_ARMS:
        return None
    run_dir = Path(cfg.engine.run_dir)
    path = run_dir / INIT_FILE if (run_dir / INIT_META).exists() else resolve_init(cfg.engine.init_from)[0]
    base_map = SpeakerMap.from_checkpoint(torch.load(path, map_location="cpu", weights_only=True))
    if base_map is None:
        raise RuntimeError(f"the init_from base {path} has no speaker map: not a base for arm {cfg.arm}")
    return base_map


def speaker_map(cfg: TrainConfig, base_map: SpeakerMap | None = None) -> SpeakerMap | None:
    """R1-spk: the frozen speaker map, checked against n_spks and the validation speakers. A base run
    builds it from its training manifest; an adaptation keeps its base's map and appends its one
    speaker (the mean row). None for the arms without speaker ids."""
    if cfg.model.n_spks == 1:
        return None
    d = cfg.data
    if cfg.adapt is None:
        train, adapt = manifest_speakers(d.train_manifest), None
    else:
        train, adapt_speakers = base_map.speakers, set(manifest_speakers(d.train_manifest))
        if len(adapt_speakers) != 1:
            raise ValueError(f"an adaptation set must hold one speaker, {d.train_manifest} has {len(adapt_speakers)}")
        (adapt,) = adapt_speakers
    return SpeakerMap.build(
        train, n_spks=cfg.model.n_spks, val_speakers=manifest_speakers(d.val_manifest), adapt_speaker=adapt
    )


def stress_label_store(cfg: TrainConfig) -> StressLabelStore | None:
    """S2 (research/26 A4 and A15): the A4′ labeller sidecar, read once and checked against
    ``data.stress_labels.sha256`` and against ``model.n_stress_ids`` (one embedding row per stress id, unknown
    included: S2's ``n_stress``, S5's ``dp_stress.n``); None for the other arms and the espeak_legacy test hatch."""
    s = cfg.data.stress_labels
    if s is None:
        return None
    store = StressLabelStore.load(s.sidecar, s.sha256)
    store.check_n_stress(cfg.model.n_stress_ids)  # S5: the DP embedding's rows (dp_stress.n), S2: n_stress
    return store


def build_dataset(
    cfg: TrainConfig, speakers: SpeakerMap | None, stress_labels: StressLabelStore | None = None
) -> TextMelDataset:
    d = cfg.data
    return TextMelDataset(
        d.train_manifest,
        None,
        d.add_blank,
        d.n_fft,
        d.n_feats,
        d.sample_rate,
        d.hop_length,
        d.win_length,
        d.f_min,
        d.f_max,
        stress_mode=d.stress_mode,
        speaker_ids=speakers.index if speakers else None,
        stress_labels=stress_labels,
    )


def validate(cfg: DictConfig) -> TrainConfig:
    return TrainConfig.model_validate(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))


def load_config(overrides: list[str]) -> TrainConfig:
    """Compose and validate without running (tests, the porting gate)."""
    with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return validate(hydra.compose("train", overrides=overrides))


def build_engine(cfg: TrainConfig) -> Engine:
    d = cfg.data
    # the adaptation set and validation speakers are checked here, before the engine pins the base
    speakers = speaker_map(cfg, base_speaker_map(cfg))
    labels = stress_label_store(cfg)
    dataset = build_dataset(cfg, speakers, labels)
    adapter = GradTTSAdapter(cfg, speakers, stress_labels=labels)
    # the engine adds the base's init_from_sha256 to the identity; S2 adds stress_labels_sha256 (TrainConfig)
    identity_config = cfg.identity_config()
    if speakers is not None:  # a different map is a different run (resume refused)
        identity_config |= speakers.state()
    identity = run_identity(identity_config, str(HERE), d.train_manifest)
    tags = {
        "model": cfg.model_name,
        "arm": cfg.arm,
        "seed": cfg.seed,
        "round": cfg.arm.split("_", 1)[0],
        "umbrella_sha": os.environ.get("RO_TTS_UMBRELLA_SHA", "unknown"),
        "code_commit": identity["code_commit"],
        "train_manifest_sha256": identity["train_manifest_sha256"],
        "image": identity["image"],
        "torch": identity["torch"],
        "deterministic": cfg.engine.deterministic,
        "compile": bool(cfg.engine.compile_targets),
        "adapt": cfg.adapt.name if cfg.adapt else "none",
    }
    # the validated resolved config (plain JSON types), with the speaker map: run_dir/config.json,
    # MLflow (params and config/resolved.json) and every export's "config"
    resolved = cfg.model_dump(mode="json") | (speakers.state() if speakers else {})
    return Engine(
        cfg.engine,
        adapter,
        dataset,
        TextMelBatchCollate(),
        identity,
        params=resolved,
        tags=tags,
        resolved_config=resolved,
    )


# Process exit code per Engine.fit() result: the queue records exit 0 as done and starts --after stages, so a
# capped ("budget") or SIGTERM-stopped ("stopped") run must not exit 0 (research/30 audit CR3). status.json and
# segments.json keep the details; a resumable stop is not a failure, it just isn't "done".
EXIT_CODES = {"finished": 0, "budget": 3, "stopped": 4}


def exit_code(result: str) -> int:
    """0 for a finished run, 3 for a GPU-budget stop, 4 for a signal or stop_after_step stop."""
    return EXIT_CODES[result]


@hydra.main(version_base="1.3", config_path="configs", config_name="train")
def main(cfg: DictConfig) -> None:
    engine = build_engine(validate(cfg))
    result = engine.fit()
    print(f"[train_engine] {result} at step {engine.step}")
    # One run per process (the queue, ro_tts_run). Under a Hydra `-m` multirun this SystemExit, a 0 included, is not
    # caught as a job failure: it ends the whole sweep after the first job. Sweeps go through the queue instead
    # (audit nit N6).
    sys.exit(exit_code(result))


if __name__ == "__main__":
    main()
