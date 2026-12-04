"""ADR 0013 A3 through the engine on any device (the V100 check of READINESS R4).

    python scripts/resume_check.py --out /store/runs/smoke-x/resume --rows 160 --steps 30 \
        --stop 15 --stop 20 [hydra overrides, e.g. compile=inductor]

Without a ``compile=`` override it runs eager, as before (train.yaml now defaults to inductor).

Builds a train manifest from the first ``--rows`` rows of the Round 1 train split, runs two
uninterrupted A/A controls, then one run per ``--stop`` step that stops there and resumes. With
batch 16 and 160 rows an epoch is 10 batches, so 15 is mid-epoch and 20 an epoch boundary.
Every logged quantity (losses, grad norms, lr) and the final weights and optimizer state must be
bit-identical to control A, and the controls to each other. Prints one JSON verdict line.

``--per-speaker N`` (speaker arms) takes the first N rows of every training speaker instead of the
first ``--rows`` rows, so the map has all 16 speakers (N = 10: 160 rows, the same epoch length); the
Round 1 ``val.jsonl`` is copied next to it for the validation-speaker check.
"""

import argparse
import itertools
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
SRC = "/store/manifests/swara1-round1-f30751f/train.jsonl"


def run(run_dir, manifests, steps, overrides, stop=0):
    cmd = [
        sys.executable,
        "train_engine.py",
        f"data.manifest_dir={manifests}",
        f"engine.run_dir={run_dir}",
        f"engine.max_steps={steps}",
        "engine.log_every=1",
        "engine.save_every=100000",
        "engine.experiment=null",
        f"engine.stop_after_step={stop}",
        *overrides,
    ]
    res = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if res.returncode != (4 if stop else 0):  # research/30 CR3: a stop_after_step stop exits 4, a finished run 0
        sys.exit(f"exit {res.returncode}\n" + res.stdout[-2000:] + res.stderr[-4000:])
    return res.stdout


def rows(run_dir):
    out = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    return [{k: v for k, v in r.items() if k not in ("time", "elapsed")} for r in out]


def final(run_dir):
    d = run_dir / "checkpoints"
    gen = json.loads((d / "manifest.json").read_text())["generations"][-1]
    return gen["step"], torch.load(d / gen["file"], map_location="cpu", weights_only=True)


def tensors_equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(tensors_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(tensors_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def compare(a, b, steps):
    ra, rb = rows(a), rows(b)
    sa, ca = final(a)
    sb, cb = final(b)
    diff_steps = [x["step"] for x, y in zip(ra, rb, strict=False) if x != y]
    return {
        "rows": len(rb),
        "final_step": sb,
        "rows_identical": ra == rb and len(ra) == steps,
        "first_differing_step": diff_steps[0] if diff_steps else None,
        "weights_identical": sa == sb == steps and tensors_equal(ca["model"], cb["model"]),
        "optimizer_identical": tensors_equal(ca["optimizer"], cb["optimizer"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=160)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--stop", type=int, action="append", default=[])
    ap.add_argument("--per-speaker", type=int, default=0)
    args, overrides = ap.parse_known_args()
    if not any(o.startswith("compile=") for o in overrides):
        overrides = ["compile=eager", *overrides]  # the default this check was written with
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty; old runs would be resumed instead of rerun")
    manifests = args.out / "manifests"
    manifests.mkdir(parents=True)
    with open(SRC, encoding="utf-8") as fh:
        if args.per_speaker:
            seen, lines = Counter(), []
            for line in fh:
                spk = json.loads(line)["speaker"]
                if seen[spk] < args.per_speaker:
                    seen[spk] += 1
                    lines.append(line)
            if set(seen.values()) != {args.per_speaker}:
                sys.exit(f"{SRC}: a speaker has fewer than {args.per_speaker} rows")
            args.rows = args.per_speaker * len(seen)
            print(f"[resume_check] {len(seen)} speakers x {args.per_speaker} rows", file=sys.stderr)
        else:
            lines = list(itertools.islice(fh, args.rows))
    if len(lines) != args.rows:
        sys.exit(f"{SRC} has only {len(lines)} rows")
    (manifests / "train.jsonl").write_text("".join(lines), encoding="utf-8")
    shutil.copyfile(Path(SRC).with_name("val.jsonl"), manifests / "val.jsonl")
    a, b = args.out / "control_a", args.out / "control_b"
    for d in (a, b):
        run(d, manifests, args.steps, overrides)
    result = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "overrides": overrides,
        "aa": compare(a, b, args.steps),
    }
    for stop in args.stop:
        d = args.out / f"resume_{stop}"
        first = run(d, manifests, args.steps, overrides, stop=stop)
        second = run(d, manifests, args.steps, overrides)
        assert "stopped at step" in first and f"at step {stop}," in second, (first, second)
        result[f"resume_{stop}"] = compare(a, d, args.steps)
    checks = [v for k, v in result.items() if isinstance(v, dict)]
    ok = all(c["rows_identical"] and c["weights_identical"] and c["optimizer_identical"] for c in checks)
    print(json.dumps(result | {"verdict": "PASS" if ok else "FAIL"}))


if __name__ == "__main__":
    main()
