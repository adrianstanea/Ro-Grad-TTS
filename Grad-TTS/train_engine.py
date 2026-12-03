"""Grad-TTS training on the shared accelerate engine (ro_tts_train.Engine; ADR 0017, ADR 0013).

    python train_engine.py experiment=round1 seed=1               # round1 | round1_marks | round2_s2 | round1_spk
    python train_engine.py experiment=round1 seed=1 compile=eager # no torch.compile (tests, porting gate)
    python train_engine.py experiment=round1 adapt=bas_10 adapt.init_from=/store/runs/.../step-*.pt

Hydra composes configs/train.yaml, then gradtts_ro.config.TrainConfig validates the resolved tree
(unknown keys refused). The run resumes automatically from engine.run_dir; the resolved config and
the run identity go to MLflow (one run per run directory) and to run_dir/config.json.
This replaces params.py/GRADTTS_ARM and train_round1.py for the Round arms; train_round1.py is kept
only as the reference of the porting gate (tests/test_porting_gate.py).
"""

import hashlib
import io
import json
import os
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from ro_tts_train import Engine, run_identity
from ro_tts_train.checkpoint import _publish_bytes, atomic_write_text
from ro_tts_train.identity import file_sha256

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import TextMelBatchCollate, TextMelDataset  # noqa: E402
from gradtts_ro.adapter import GradTTSAdapter  # noqa: E402
from gradtts_ro.config import SPEAKER_ARMS, TrainConfig  # noqa: E402
from gradtts_ro.speakers import SpeakerMap, manifest_speakers  # noqa: E402

CONFIG_DIR = HERE / "configs"


class GradTTSEngine(Engine):
    """Engine plus three Grad-TTS run needs the engine has no public hook for (reported as engine
    change requests): the resolved config written to run_dir/config.json and logged to MLflow once
    the checkpoint lock is held and the identity check passed on a fresh run; and weights exported
    at fixed steps (adaptation checkpoints at 120/400/1000/4000) outside the checkpoint rotation."""

    def __init__(self, *args, keep_steps: tuple[int, ...] = (), **kwargs):
        self.keep_steps = frozenset(keep_steps)
        super().__init__(*args, **kwargs)  # params: the resolved config
        self.kept = self.run_dir / "kept"

    def _open_tracker(self, state):
        tracker = super()._open_tracker(state)  # identity checked here; the store lock is already held
        for stale in self.kept.glob(".*.tmp-*"):
            stale.unlink()  # left by a crash during an export
        if state is None:
            atomic_write_text(self.run_dir / "config.json", json.dumps(self.params, indent=1))
            tracker.log_dict(self.params, "config/resolved.json")
        return tracker

    def _after_step(self, epoch, consumed, out, store, stop):
        # Export before the step's checkpoint is published: a crash in between replays this step.
        if self.step in self.keep_steps:
            weights = {"model": self.unwrapped.state_dict(), "step": self.step, "arm": self.params["arm"]}
            weights |= self.adapter.state_dict()  # R1-spk: the speaker map, with the adaptation speaker
            self.kept.mkdir(exist_ok=True)
            _publish_bytes(self.kept, f"step-{self.step:09d}.pt", _to_bytes(weights | {"identity": self.identity}))
        super()._after_step(epoch, consumed, out, store, stop)


def _to_bytes(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def pin_base_weights(
    init_from: str, run_dir: Path, arm: str, check: Callable[[SpeakerMap | None], object] = lambda base_map: None
) -> tuple[str, str, SpeakerMap | None]:
    """Copy the base weights into run_dir/init_from.pt on the first start, so an adaptation can
    resume after the base checkpoint rotated away. Returns (local copy, source sha256, the base's
    speaker map); refuses a different base, or a base trained for another arm (when the file records
    it, and always by the speaker map: a speaker arm needs one, the other arms refuse one). The source,
    its sha256 and the map are kept in run_dir/init_from.json, so a resume doesn't reload the weights.
    ``check(base_map)`` runs before anything is written, so a run refused by it leaves no pinned base."""
    local, meta_path = run_dir / "init_from.pt", run_dir / "init_from.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if Path(init_from).exists() and file_sha256(init_from) != meta["source_sha256"]:
            raise RuntimeError(f"{init_from} differs from the base this run started from ({meta['source']})")
        base_map = SpeakerMap.model_validate(meta["speaker_map"]) if meta.get("speaker_map") else None
        check(base_map)
        return str(local), meta["source_sha256"], base_map
    data = Path(init_from).read_bytes()
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if state.get("arm", arm) != arm:
        raise RuntimeError(f"{init_from} was trained for arm {state['arm']}, not {arm}")
    base_map = SpeakerMap.from_checkpoint(state)
    if (base_map is not None) != (arm in SPEAKER_ARMS):
        what = "has a speaker map (a speaker-id base)" if base_map else "has no speaker map"
        raise RuntimeError(f"{init_from} {what}: not a base for arm {arm}")
    if base_map is not None and base_map.adapt_speaker is not None:
        raise RuntimeError(f"{init_from} is an adaptation of {base_map.adapt_speaker!r}, not a base")
    check(base_map)
    meta = {"source": str(init_from), "source_sha256": hashlib.sha256(data).hexdigest()}
    if base_map is not None:
        meta["speaker_map"] = base_map.model_dump(mode="json")
    run_dir.mkdir(parents=True, exist_ok=True)
    _publish_bytes(run_dir, local.name, _to_bytes({"model": state.get("model", state)}))
    atomic_write_text(meta_path, json.dumps(meta))  # last: marks the pinned copy complete
    return str(local), meta["source_sha256"], base_map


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


def build_dataset(cfg: TrainConfig, speakers: SpeakerMap | None) -> TextMelDataset:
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
    )


def validate(cfg: DictConfig) -> TrainConfig:
    return TrainConfig.model_validate(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))


def load_config(overrides: list[str]) -> TrainConfig:
    """Compose and validate without running (tests, the porting gate)."""
    with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return validate(hydra.compose("train", overrides=overrides))


def build_engine(cfg: TrainConfig) -> GradTTSEngine:
    d = cfg.data
    run_dir = Path(cfg.engine.run_dir)
    init_from, base_sha, base_map = None, None, None
    if cfg.adapt:  # the adaptation set and validation speakers are checked before the base is pinned
        check = partial(speaker_map, cfg)
        init_from, base_sha, base_map = pin_base_weights(cfg.adapt.init_from, run_dir, cfg.arm, check)
    speakers = speaker_map(cfg, base_map)
    dataset = build_dataset(cfg, speakers)
    # a resume loads its weights from the checkpoint, so the base is only loaded on a fresh run
    fresh = not (run_dir / "checkpoints" / "manifest.json").exists()
    adapter = GradTTSAdapter(cfg, init_from if fresh else None, speakers)
    identity_config = cfg.identity_config() | {"init_from_sha256": base_sha}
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
    resolved = cfg.model_dump(mode="json") | (speakers.state() if speakers else {})
    return GradTTSEngine(
        cfg.engine,
        adapter,
        dataset,
        TextMelBatchCollate(),
        identity,
        params=resolved,
        tags=tags,
        keep_steps=cfg.adapt.keep_steps if cfg.adapt else (),
    )


@hydra.main(version_base="1.3", config_path="configs", config_name="train")
def main(cfg: DictConfig) -> None:
    build_engine(validate(cfg)).fit()


if __name__ == "__main__":
    main()
