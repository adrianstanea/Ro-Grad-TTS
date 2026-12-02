"""Grad-TTS training on the shared accelerate engine (ro_tts_train.Engine; ADR 0017, ADR 0013).

    python train_engine.py experiment=round1 seed=1                  # round1 | round1_marks | round2_s2
    python train_engine.py experiment=round1 seed=1 compile=inductor # torch.compile encoder + estimator
    python train_engine.py experiment=round1 adapt=bas_10 adapt.init_from=/store/runs/.../step-*.pt

Hydra composes configs/train.yaml, then gradtts_ro.config.TrainConfig validates the resolved tree
(unknown keys refused). The run resumes automatically from engine.run_dir; the resolved config and
the run identity go to MLflow (one run per run directory) and to run_dir/config.json.
This replaces params.py/GRADTTS_ARM and train_round1.py for the Round arms; train_round1.py is kept
only as the reference of the porting gate (tests/test_porting_gate.py).
"""

import io
import json
import os
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf
from ro_tts_train import Engine, run_identity
from ro_tts_train.checkpoint import _publish_bytes, atomic_write_text
from ro_tts_train.identity import file_sha256

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data import TextMelBatchCollate, TextMelDataset  # noqa: E402
from gradtts_ro.adapter import GradTTSAdapter  # noqa: E402
from gradtts_ro.config import TrainConfig  # noqa: E402
from gradtts_ro.text_processing import symbols  # noqa: E402

CONFIG_DIR = HERE / "configs"


class GradTTSEngine(Engine):
    """Engine plus two Grad-TTS run needs the engine has no public hook for (reported as an engine
    change request): the full resolved config as an MLflow artifact on a fresh run, and weights
    exported at fixed steps (adaptation checkpoints at 120/400/1000/4000) outside the rotation."""

    def __init__(self, *args, resolved: dict, keep_steps: tuple[int, ...] = (), **kwargs):
        self.resolved, self.keep_steps = resolved, frozenset(keep_steps)
        super().__init__(*args, **kwargs)

    def _open_tracker(self, state):
        tracker = super()._open_tracker(state)
        if state is None:
            tracker.log_dict(self.resolved, "config/resolved.json")
        return tracker

    def _after_step(self, epoch, consumed, out, store, stop):
        super()._after_step(epoch, consumed, out, store, stop)
        if self.step in self.keep_steps:  # atomic + checksummed like CheckpointStore; replays rewrite it
            import torch

            buf = io.BytesIO()
            torch.save({"model": self.unwrapped.state_dict(), "step": self.step, "identity": self.identity}, buf)
            kept = self.run_dir / "kept"
            kept.mkdir(exist_ok=True)
            _publish_bytes(kept, f"step-{self.step:09d}.pt", buf.getvalue())


def validate(cfg: DictConfig) -> TrainConfig:
    return TrainConfig.model_validate(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))


def load_config(overrides: list[str]) -> TrainConfig:
    """Compose and validate without running (tests, the porting gate)."""
    with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return validate(hydra.compose("train", overrides=overrides))


def build_engine(cfg: TrainConfig) -> GradTTSEngine:
    d = cfg.data
    dataset = TextMelDataset(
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
    )
    init_from = cfg.adapt.init_from if cfg.adapt else None
    adapter = GradTTSAdapter(cfg.model, d.n_feats, len(symbols) + 1, cfg.optim.lr, init_from)
    identity = run_identity(
        cfg.identity_config() | {"init_from_sha256": file_sha256(init_from) if init_from else None},
        str(HERE),
        d.train_manifest,
    )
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
    resolved = cfg.model_dump(mode="json")
    run_dir = Path(cfg.engine.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(run_dir / "config.json", json.dumps(resolved, indent=1))
    return GradTTSEngine(
        cfg.engine,
        adapter,
        dataset,
        TextMelBatchCollate(),
        identity,
        params=resolved,
        tags=tags,
        resolved=resolved,
        keep_steps=cfg.adapt.keep_steps if cfg.adapt else (),
    )


@hydra.main(version_base="1.3", config_path="configs", config_name="train")
def main(cfg: DictConfig) -> None:
    build_engine(validate(cfg)).fit()


if __name__ == "__main__":
    main()
