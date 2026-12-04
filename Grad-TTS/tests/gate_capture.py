"""Porting-gate capture (ADR 0017 item 3): run N training steps through one path and record every
quantity the gate compares. Used by tests/test_porting_gate.py, one subprocess per run.

    python tests/gate_capture.py reference|engine --arm A --manifests D --run-dir R --out F.pt
        [--steps 3] [--seed 3] [--batch-size 2] [--deterministic] [--reseed] [engine overrides...]

``reference`` runs the legacy ``train_round1.py`` (the verified loop) unchanged; ``engine`` runs
``train_engine.py`` (ro_tts_train.Engine + GradTTSAdapter). The same hooks wrap both paths at the
class level, so neither path is edited for the gate:

- ``GradTTS.compute_loss``: initial weights (first call), the batch, and the three losses;
- ``torch.nn.utils.clip_grad_norm_``: gradients before clipping and the returned norm, per group;
- ``torch.optim.Adam.step``: gradients after clipping (what the optimizer sees) and the parameters
  after the update.

``--reseed`` (reference only) reseeds Python/NumPy/torch from (seed, step) at the start of each
step, exactly as the engine does with ``reseed_every_step=True``, so the production engine setting
can be compared with the reference step function.
"""

import argparse
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

REC = {"init": None, "batch": [], "loss": [], "pre_clip": [], "norm": [], "post_clip": [], "param": []}


def _cpu(t):
    return None if t is None else t.detach().cpu().clone()


def install(reseed_seed=None):
    from gradtts_ro.model import GradTTS

    orig_loss, orig_clip, orig_step = GradTTS.compute_loss, torch.nn.utils.clip_grad_norm_, torch.optim.Adam.step
    calls = [0]

    def compute_loss(self, x, x_lengths, y, y_lengths, spk=None, out_size=None, stress=None):
        if REC["init"] is None:
            REC["init"] = {k: _cpu(v) for k, v in self.state_dict().items()}
        if reseed_seed is not None:
            from ro_tts_train.engine import _reseed

            _reseed(reseed_seed, calls[0])
        calls[0] += 1
        REC["batch"].append([_cpu(t) for t in (x, x_lengths, y, y_lengths, stress)])
        out = orig_loss(self, x, x_lengths, y, y_lengths, spk=spk, out_size=out_size, stress=stress)
        REC["loss"].append(torch.stack([_cpu(o) for o in out]))
        return out

    def clip(parameters, max_norm, *args, **kwargs):
        params = list(parameters)
        REC["pre_clip"].append([_cpu(p.grad) for p in params])
        norm = orig_clip(params, max_norm, *args, **kwargs)
        REC["norm"].append(_cpu(norm))
        return norm

    def step(self, *args, **kwargs):
        params = [p for g in self.param_groups for p in g["params"]]
        REC["post_clip"].append([_cpu(p.grad) for p in params])
        out = orig_step(self, *args, **kwargs)
        REC["param"].append([_cpu(p) for p in params])
        return out

    GradTTS.compute_loss = compute_loss
    torch.nn.utils.clip_grad_norm_ = clip
    torch.optim.Adam.step = step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", choices=["reference", "engine"])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--reseed", action="store_true", help="reference: per-step reseeding as in the engine")
    args, overrides = ap.parse_known_args()
    os.environ.pop("MLFLOW_TRACKING_URI", None)
    os.chdir(HERE)

    if args.path == "reference":
        os.environ["GRADTTS_ARM"] = args.arm
        os.environ["ROUND1_MANIFESTS"] = args.manifests
        install(args.seed if args.reseed else None)
        import train_round1

        sys.argv = [
            "train_round1.py",
            "--seed",
            str(args.seed),
            "--batch-size",
            str(args.batch_size),
            "--max-steps",
            str(args.steps),
            "--log-every",
            "1",
            "--num-workers",
            "0",
            "--run-dir",
            args.run_dir,
        ] + (["--deterministic"] if args.deterministic else [])
        assert train_round1.main() == 0
    else:
        os.environ.pop("GRADTTS_ARM", None)
        install()
        import train_engine

        if args.arm == "round2_s2":
            # The reference loop (train_round1.py) takes espeak-ng's stress marks; S2 now trains on A4 labels
            # (research/26 A4), so the gate compares through the tests-only espeak_legacy hatch (untracked run).
            overrides = ["+data.stress_labels_source=espeak_legacy", *overrides]
        if not any(o.startswith("compile=") for o in overrides):
            # The R3 gate compares eager against the eager reference loop (train.yaml now defaults to inductor).
            overrides = ["compile=eager", *overrides]
        cfg = train_engine.load_config(
            [
                f"experiment={args.arm}",
                f"seed={args.seed}",
                f"data.manifest_dir={args.manifests}",
                f"engine.batch_size={args.batch_size}",
                f"engine.max_steps={args.steps}",
                "engine.log_every=1",
                "engine.num_workers=0",
                f"engine.run_dir={args.run_dir}",
                "engine.experiment=null",
                f"engine.deterministic={str(args.deterministic).lower()}",
                *overrides,
            ]
        )
        assert train_engine.build_engine(cfg).fit() == "finished"
    REC["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    torch.save(REC, args.out)


if __name__ == "__main__":
    main()
