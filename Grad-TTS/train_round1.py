"""LEGACY: Round 1-3 Grad-TTS training with exact resume (dissertation repo: docs/ROUND1.md, ADR 0013).

The Round arms now run only through ``train_engine.py`` (shared ro_tts_train.Engine, Hydra configs).
This script is kept unchanged as the verified reference of the porting gate
(tests/test_porting_gate.py); don't start Round runs with it.

    GRADTTS_ARM=round1 python train_round1.py --seed 1

Differences from the legacy ``train.py`` (kept unchanged):
- stops at a step count (``params.n_iterations``), not an epoch count;
- full-state checkpoints (model, optimizer, step, sampler position, every RNG, run identity) are
  published atomically with two verified generations and fallback (``ro_tts_train``);
- the run resumes automatically from its checkpoint directory, refusing if the run identity
  (config, code commit, train manifest, torch) changed;
- the data order depends only on (seed, epoch); DataLoader worker seeds come from a dedicated
  generator, so creating an iterator never moves the global RNG;
- SIGTERM/SIGINT finish the current step, save and exit with a status record.
No vocoder synthesis runs during training; evaluation reads the checkpoints separately.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import params as p
from data import TextMelBatchCollate, TextMelDataset
from gradtts_ro.model import GradTTS
from gradtts_ro.text_processing import symbols
from ro_tts_train import (CheckpointStore, GracefulStop, ResumableBatchSampler, RunTracker, capture_rng,
                          check_identity, experiment_name, restore_rng, run_identity)

HERE = Path(__file__).resolve().parent


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=p.seed)
    ap.add_argument("--max-steps", type=int, default=getattr(p, "n_iterations", 1_125_000))
    ap.add_argument("--batch-size", type=int, default=p.batch_size)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--run-dir", type=Path, default=None, help="default: <params.log_dir>/seed-<seed>")
    ap.add_argument("--stop-after-step", type=int, default=0, help="test hook: behave as if SIGTERM arrived")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile encoder and score-network forwards (dynamic shapes); checkpoints unchanged")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic CUDA kernels (slower); used to check resume on the GPU bit for bit")
    return ap.parse_args()


def run_config(args) -> dict:
    keys = ("arm", "stress_mode", "n_stress", "train_filelist_path", "add_blank", "n_feats", "n_fft", "sample_rate",
            "hop_length", "win_length", "f_min", "f_max", "n_enc_channels", "filter_channels", "filter_channels_dp",
            "n_enc_layers", "enc_kernel", "enc_dropout", "n_heads", "window_size", "dec_dim", "beta_min", "beta_max",
            "pe_scale", "learning_rate", "out_size")
    return {k: getattr(p, k) for k in keys} | {"seed": args.seed, "batch_size": args.batch_size,
                                               "max_steps": args.max_steps}


def write_status(run_dir: Path, **fields) -> None:
    tmp = run_dir / ".status.json.tmp"
    tmp.write_text(json.dumps(fields | {"time": time.time()}))
    os.replace(tmp, run_dir / "status.json")


def main() -> int:
    args = parse_args()
    if not p.arm:
        sys.exit("set GRADTTS_ARM=round1|round1_marks|round2_s2")
    run_dir = args.run_dir or Path(p.log_dir) / f"seed-{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must precede the first cuBLAS call
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = TextMelDataset(p.train_filelist_path, None, p.add_blank, p.n_fft, p.n_feats, p.sample_rate,
                             p.hop_length, p.win_length, p.f_min, p.f_max, stress_mode=p.stress_mode)
    # Seed after building the dataset. Before A6 TextMelDataset reseeded Python's global RNG with params.seed, which
    # would have made every --seed share the same crop offsets (random.choice in compute_loss); it no longer touches
    # the global RNG, and this order keeps the gate reference's trajectory unchanged.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    sampler = ResumableBatchSampler(len(dataset), args.batch_size, seed=args.seed)
    if len(sampler) == 0:
        sys.exit(f"{len(dataset)} utterances is fewer than one batch of {args.batch_size}")
    worker_gen = torch.Generator()
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=TextMelBatchCollate(),
                        num_workers=args.num_workers, generator=worker_gen)

    model = GradTTS(len(symbols) + 1, 1, None, p.n_enc_channels, p.filter_channels, p.filter_channels_dp,
                    p.n_heads, p.n_enc_layers, p.enc_kernel, p.enc_dropout, p.window_size, p.n_feats, p.dec_dim,
                    p.beta_min, p.beta_max, p.pe_scale, n_stress=p.n_stress).to(device)
    if args.compile:  # compile forwards, not modules, so state_dict keys and checkpoints stay identical
        model.encoder.forward = torch.compile(model.encoder.forward, dynamic=True)
        model.decoder.estimator.forward = torch.compile(model.decoder.estimator.forward, dynamic=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=p.learning_rate)

    identity = run_identity(run_config(args), str(HERE), p.train_filelist_path)
    store = CheckpointStore(run_dir / "checkpoints", run_uid=f"gradtts-{p.arm}-seed{args.seed}")
    step = 0
    state, gen = store.load_latest(map_location="cpu")  # RNG states must stay on CPU; load_state_dict moves weights

    # MLflow (ADR 0004): one run per run directory, its id kept in run.json and in every checkpoint.
    if (state is not None and state["identity"].get("mlflow_run_id") is None
            and os.environ.get("MLFLOW_TRACKING_URI") and not (run_dir / "run.json").exists()):
        sys.exit("this run's checkpoints were made without MLflow tracking; unset MLFLOW_TRACKING_URI to resume it")
    run_name = f"gradtts-{p.arm}-seed{args.seed}"
    tracker = RunTracker.open(
        run_dir, experiment_name("gradtts", p.arm), run_name, params=run_config(args),
        tags={"model": "gradtts", "arm": p.arm, "seed": args.seed, "round": p.arm.split("_", 1)[0],
              "umbrella_sha": os.environ.get("RO_TTS_UMBRELLA_SHA", "unknown"), "code_commit": identity["code_commit"],
              "train_manifest_sha256": identity["train_manifest_sha256"], "image": identity["image"],
              "torch": identity["torch"], "deterministic": args.deterministic, "compile": args.compile})
    identity["mlflow_run_id"] = tracker.run_id
    import atexit  # pylint: disable=import-outside-toplevel

    atexit.register(lambda: tracker.close("FAILED") if tracker.enabled else None)  # crash -> FAILED
    if state is None:
        tracker.log_dict(run_config(args), "config/run_config.json")
        tracker.log_dict(identity, "config/identity.json")
    if state is not None:
        check_identity(state["identity"], identity)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        sampler.load_position(state["sampler"])
        restore_rng(state["rng"])
        print(f"[train_round1] resumed {gen['file']} at step {step}, epoch {sampler.epoch}, batch {sampler.start}")
    else:
        print(f"[train_round1] fresh run in {run_dir}")

    from torch.utils.tensorboard import SummaryWriter  # pylint: disable=import-outside-toplevel

    writer = SummaryWriter(log_dir=str(run_dir / "tb"), purge_step=step)
    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.exists():  # drop rows from steps rolled back by a crash after the last checkpoint
        kept = [l for l in metrics_path.read_text().splitlines() if l and json.loads(l)["step"] <= step]
        metrics_path.write_text("".join(l + "\n" for l in kept))
    metrics = open(metrics_path, "a", encoding="utf-8")
    stop = GracefulStop()
    write_status(run_dir, state="running", step=step)

    def save(consumed: int) -> None:
        store.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                    "sampler": sampler.position(consumed), "rng": capture_rng(), "identity": identity}, step)

    while step < args.max_steps:
        epoch, consumed = sampler.epoch, sampler.start
        worker_gen.manual_seed(args.seed * 1_000_003 + epoch)
        for batch in loader:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            x, x_lengths = batch["x"].to(device), batch["x_lengths"].to(device)
            y, y_lengths = batch["y"].to(device), batch["y_lengths"].to(device)
            stress = batch["stress"].to(device) if "stress" in batch else None
            dur_loss, prior_loss, diff_loss = model.compute_loss(x, x_lengths, y, y_lengths, out_size=p.out_size,
                                                                 stress=stress)
            (dur_loss + prior_loss + diff_loss).backward()
            enc_norm = torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), max_norm=1)
            dec_norm = torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), max_norm=1)
            optimizer.step()
            step += 1
            consumed += 1

            if step % args.log_every == 0:
                rec = {"step": step, "epoch": epoch, "time": time.time(), "dur": dur_loss.item(), "prior": prior_loss.item(),
                       "diff": diff_loss.item(), "enc_norm": float(enc_norm), "dec_norm": float(dec_norm)}
                metrics.write(json.dumps(rec) + "\n")
                metrics.flush()
                for k in ("dur", "prior", "diff", "enc_norm", "dec_norm"):
                    writer.add_scalar(f"train/{k}", rec[k], step)
                tracker.log_metrics({f"train/{k}": rec[k] for k in ("dur", "prior", "diff", "enc_norm", "dec_norm")}, step)

            if args.stop_after_step and step == args.stop_after_step:
                stop.requested = True
            if step % args.save_every == 0 or stop.requested or step >= args.max_steps:
                save(consumed)
            if stop.requested:
                write_status(run_dir, state="stopped", step=step, signal=stop.signum)
                print(f"[train_round1] stopped at step {step}; checkpoint saved")
                tracker.close("KILLED")
                store.close()
                return 0
            if step >= args.max_steps:
                break
        else:
            sampler.set_epoch(epoch + 1)

    write_status(run_dir, state="finished", step=step)
    tracker.close("FINISHED")
    store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
