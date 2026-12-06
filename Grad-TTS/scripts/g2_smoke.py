"""G2 P-gate (part 2): the 1,000-step finite smoke of round3_g2 (docs/collab/contract/G2-brief.md §6 P0-P5, "as for
S5"; modelled on scripts/s5_smoke.py and the Matcha D1 scripts/d1_smoke.py), on the V100.

    python scripts/g2_smoke.py --out /store/runs/<dir> [--steps 1000] [--seed 1] [--val-batches N] [hydra overrides]

Trains ``experiment=round3_g2`` at its own settings (train.yaml: fp32, ``compile=inductor``, deterministic, batch 16,
the Round 1 SWARA manifests, 16 speakers) for ``--steps`` steps, logging every step, in ``<out>/run``. The training
runs in a child process of this script (``python scripts/g2_smoke.py --child ...``: ``train_engine.build_engine`` and
``Engine.fit``, as ``train_engine.py`` runs them), which also records the peak memory. The MLflow experiment is
``smoke-gradtts`` (``engine.experiment=null`` among the overrides runs it untracked), as scripts/s5_smoke.py. Then
it checks, and prints one JSON verdict line (also written to ``<out>/g2_smoke.json``, for a failed run too):

- the run exited 0 and finished at ``--steps``, one metrics row per step;
- every logged value of every row is finite (the engine logs a non-finite value as null); every row logs
  ``cfm_loss`` and none logs ``diff`` or ``diff_loss`` (THESIS §10 answer 3);
- every tensor of the final checkpoint's model and optimizer state is finite;
- G2 trained: the velocity head ``decoder.estimator.final_conv.weight`` moved from its init, rebuilt here from the
  run's resolved config as the engine builds it (``set_seed`` of the seed, then the adapter);
- validation: the Grad-TTS adapter has no engine ``validate`` hook (Round 1, S2 and S5 train without one), so the
  final export is validated here instead, on the Round 1 validation split (``data.val_manifest``): eval mode, no
  grad, torch seed ``--seed``, the same ``compute_loss`` as training (out_size 172), batch 16, the first
  ``--val-batches`` batches (all by default). Every batch's ``dur``, ``prior`` and ``cfm_loss`` is finite.

Reported for P4 (not part of the verdict): ``s_per_step``, the steady-state step time from the second half of the
run (after compile warm-up), and the training child's peak memory (``torch.cuda.max_memory_allocated`` and
``max_memory_reserved`` on cuda, ``ru_maxrss`` always). Nothing is synthesised, and no RoTTS-Eval/Dev data is read:
an override naming RoTTS data is refused. Paths are resolved before the run (the engine runs from the fork
directory). An ``--out`` that is not empty is refused, so an old run is never resumed instead of rerun; so are
overrides of the settings the checks rely on (``RESERVED``): pass ``--seed``/``--steps``.
"""

import argparse
import json
import math
import random
import resource
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s5_smoke import finite_tensors, last_checkpoint, read_rows, steady_s_per_step  # noqa: E402

RESERVED = ("seed", "experiment", "engine.run_dir", "engine.max_steps", "engine.log_every", "engine.save_every",
            "engine.seed", "engine.stop_after_step", "model.objective")  # fmt: skip
HEAD = "decoder.estimator.final_conv.weight"
VAL_BATCH, OUT_SIZE = 16, 172


def train_overrides(args, overrides):
    return [
        "experiment=round3_g2",
        f"seed={args.seed}",
        f"engine.run_dir={args.out / 'run'}",
        f"engine.max_steps={args.steps}",
        "engine.log_every=1",
        f"engine.save_every={args.steps}",
        "engine.experiment=smoke-gradtts",
        *overrides,
    ]


def child(out_json: Path, overrides: list[str]) -> int:
    """The training run (train_engine.py's main, in this process so its peak memory can be read)."""
    import train_engine

    engine = train_engine.build_engine(train_engine.load_config(overrides))
    result = engine.fit()
    print(f"[g2_smoke child] {result} at step {engine.step}", flush=True)
    peak = {"ru_maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    if torch.cuda.is_available():
        peak |= {
            "cuda_max_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_max_reserved_bytes": torch.cuda.max_memory_reserved(),
            "device": torch.cuda.get_device_name(0),
        }
    out_json.write_text(json.dumps({"result": result, "step": engine.step, "peak_memory": peak}), encoding="utf-8")
    return train_engine.exit_code(result)


def run(args, overrides):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", str(args.out / "child.json"),
           *train_overrides(args, overrides)]  # fmt: skip
    print("[g2_smoke]", " ".join(cmd), file=sys.stderr, flush=True)
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


def export_model(run_dir: Path, device: str):
    """(config, model) of the run's final export, eval mode, its weights loaded strictly."""
    from gradtts_ro.adapter import GradTTSAdapter
    from gradtts_ro.backend import SPEAKER_STATE_KEYS
    from gradtts_ro.config import TrainConfig

    from ro_tts_data.speakers import SpeakerMap

    index = json.loads((run_dir / "exports" / "index.json").read_text())
    entry = max(index["exports"], key=lambda e: e["step"])
    raw = torch.load(run_dir / "exports" / entry["file"], map_location="cpu", weights_only=True)
    c = TrainConfig.model_validate({k: v for k, v in raw["config"].items() if k not in SPEAKER_STATE_KEYS})
    with torch.random.fork_rng(devices=[]):
        model = GradTTSAdapter(c, SpeakerMap.from_checkpoint(raw)).build_model()
    model.load_state_dict(raw["model"])
    return c, SpeakerMap.from_checkpoint(raw), model.to(device).eval()


def validate(c, speakers, model, seed: int, max_batches: int | None) -> dict:
    """The final export's losses on the validation split (see the module docstring)."""
    from data import TextMelBatchCollate, TextMelDataset

    device = next(model.parameters()).device
    d = c.data
    dataset = TextMelDataset(
        d.val_manifest, None, d.add_blank, d.n_fft, d.n_feats, d.sample_rate, d.hop_length, d.win_length,
        d.f_min, d.f_max, stress_mode=d.stress_mode, speaker_ids=speakers.index,
    )  # fmt: skip
    loader = torch.utils.data.DataLoader(dataset, batch_size=VAL_BATCH, shuffle=False, collate_fn=TextMelBatchCollate())
    rows = []
    torch.manual_seed(seed)
    random.seed(seed)  # the decoder crop offsets
    with torch.no_grad():
        for i, b in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            b = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in b.items()}
            dur, prior, cfm = model.compute_loss(
                b["x"], b["x_lengths"], b["y"], b["y_lengths"], spk=b.get("spk"), out_size=OUT_SIZE
            )
            rows.append({"dur": float(dur), "prior": float(prior), "cfm_loss": float(cfm)})
    finite = bool(rows) and all(math.isfinite(v) for r in rows for v in r.values())
    mean = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]} if rows else None
    return {"batches": len(rows), "items": len(dataset), "finite": finite, "mean": mean}


def check(args, code):
    from accelerate.utils import set_seed
    from gradtts_ro.adapter import GradTTSAdapter

    from ro_tts_data.speakers import SpeakerMap
    from ro_tts_train import read_status

    run_dir = args.out / "run"
    rows = read_rows(run_dir / "metrics.jsonl")
    nonfinite = [
        (r.get("step"), k)
        for r in rows
        for k, v in r.items()
        if v is None or (isinstance(v, float) and not math.isfinite(v))
    ]
    try:
        state_name = read_status(run_dir).state
    except (OSError, ValueError) as exc:
        state_name = f"unreadable: {exc}"
    step, state = last_checkpoint(run_dir)
    child_json = args.out / "child.json"
    result = {
        "exit": code,
        "state": state_name,
        "final_step": step,
        "rows": len(rows),
        "steps_logged": [r.get("step") for r in rows] == list(range(1, args.steps + 1)),
        "nonfinite_logged": nonfinite[:20],
        "cfm_loss_every_row": bool(rows) and all("cfm_loss" in r for r in rows),
        "score_keys_logged": sorted({k for r in rows for k in ("diff", "diff_loss") if k in r}),
        "s_per_step": steady_s_per_step(rows, args.steps),
        "peak_memory": json.loads(child_json.read_text())["peak_memory"] if child_json.exists() else None,
    }
    ok = (
        code == 0
        and state_name == "finished"
        and step == args.steps
        and result["steps_logged"]
        and not nonfinite
        and result["cfm_loss_every_row"]
        and not result["score_keys_logged"]
    )
    if state is not None:
        n_model, bad_model = finite_tensors(state["model"])
        n_opt, bad_opt = finite_tensors(state["optimizer"])
        c, speakers, model = export_model(run_dir, "cuda" if torch.cuda.is_available() else "cpu")
        with torch.random.fork_rng(devices=[]):
            set_seed(c.engine.effective_init_seed)  # as the engine builds
            init = GradTTSAdapter(c, SpeakerMap.from_checkpoint(state)).build_model().state_dict()
        moved = not torch.equal(state["model"][HEAD].cpu(), init[HEAD])
        val = validate(c, speakers, model, args.seed, args.val_batches)
        result |= {
            "model_tensors": n_model,
            "nonfinite_model": bad_model[:20],
            "optimizer_tensors": n_opt,
            "nonfinite_optimizer": bad_opt[:20],
            "velocity_head_moved": moved,
            "validation": val,
        }
        ok = ok and not (bad_model or bad_opt) and moved and val["finite"]
    else:
        ok = False
    result["last_row"] = {k: v for k, v in rows[-1].items() if k != "time"} if rows else None
    return result | {"verdict": "PASS" if ok else "FAIL"}


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        sys.exit(child(Path(sys.argv[2]), sys.argv[3:]))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="an empty or new directory; the run goes to <out>/run")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--val-batches", type=int, default=None, help="validate on the first N batches (default: all)")
    args, overrides = ap.parse_known_args()
    args.out = args.out.resolve()  # the engine runs from ROOT
    reserved = [o for o in overrides if o.lstrip("+~").split("=", 1)[0] in RESERVED]
    if reserved:
        sys.exit(f"overrides {reserved} would change what the checks assume; use --seed/--steps/--out")
    rotts = [o for o in overrides if "rotts" in o.lower()]
    if rotts:
        sys.exit(f"overrides {rotts} name RoTTS data: the smoke trains and validates on the Round 1 SWARA splits only")
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty; an old run would be resumed instead of rerun")
    args.out.mkdir(parents=True, exist_ok=True)
    result = check(args, run(args, overrides))
    (args.out / "g2_smoke.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))
    sys.exit(0 if result["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
