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

Speaker arms (round1_spk, and round2_s2 = R1-spk plus stress ids, research/26 §3.1): ``train_round1.py`` has no
speaker input (it builds ``GradTTS(..., n_spks=1, spk_emb_dim=None, ...)``, its dataset gets no ``speaker_ids``,
its step calls ``compute_loss`` without ``spk``, and ``params.py`` has no speaker setting), so it can't run them as
it is. The reference then runs unchanged with the speaker map injected at the class level, like ``--reseed``
(``install_speakers``): the map of the training manifest (``SpeakerMap.build``, sorted unique speakers), the
upstream speaker embedding (``n_spks`` = the map's rows, ``spk_emb_dim`` from configs/model/gradtts.yaml), the
dataset's ``speaker_ids``, and each batch's ``spk`` handed to ``compute_loss``. The stress setup is the legacy
arm's (``REFERENCE_ARM``). The engine side gets ``model.n_spks`` = the map's speakers and validates on the
training manifest. ``--shift-speakers`` (reference, negative control) feeds each utterance the next speaker's id.
"""

import argparse
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

REC = {"init": None, "batch": [], "loss": [], "pre_clip": [], "norm": [], "post_clip": [], "param": []}
SPEAKER_ARMS = ("round1_spk", "round2_s2")  # gradtts_ro.config.SPEAKER_ARMS (not imported by the reference run)
REFERENCE_ARM = {"round1_spk": "round1"}  # the legacy GRADTTS_ARM with the same stress setup (params._ARMS)
SPK = {"last": None, "shift": None}  # the reference's current batch speaker ids (install_speakers)


def _cpu(t):
    return None if t is None else t.detach().cpu().clone()


def install(reseed_seed=None):
    from gradtts_ro.model import GradTTS

    orig_loss, orig_clip, orig_step = GradTTS.compute_loss, torch.nn.utils.clip_grad_norm_, torch.optim.Adam.step
    calls = [0]

    def compute_loss(self, x, x_lengths, y, y_lengths, spk=None, out_size=None, stress=None):
        if SPK["shift"] is not None:  # reference with injected speakers: train_round1.py passes no spk
            assert spk is None
            spk = SPK["last"].to(x.device)
            if SPK["shift"]:
                spk = (spk + 1) % self.n_spks
        if REC["init"] is None:
            REC["init"] = {k: _cpu(v) for k, v in self.state_dict().items()}
        if reseed_seed is not None:
            from ro_tts_train.engine import _reseed

            _reseed(reseed_seed, calls[0])
        calls[0] += 1
        REC["batch"].append([_cpu(t) for t in (x, x_lengths, y, y_lengths, stress, spk)])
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


def manifest_speaker_map(manifests):
    from ro_tts_data.speakers import SpeakerMap, manifest_speakers

    speakers = manifest_speakers(f"{manifests}/train.jsonl")
    return SpeakerMap.build(speakers, n_spks=len(set(speakers)), val_speakers=speakers)


def install_speakers(manifests, shift=False):
    """Reference only: give the unchanged ``train_round1.py`` the speaker input it lacks (see the module docstring)."""
    import data
    from omegaconf import OmegaConf

    from gradtts_ro.model import GradTTS

    smap = manifest_speaker_map(manifests)
    spk_emb_dim = OmegaConf.load(HERE / "configs" / "model" / "gradtts.yaml").spk_emb_dim
    orig_model, orig_ds, orig_collate = GradTTS.__init__, data.TextMelDataset.__init__, data.TextMelBatchCollate.__call__

    def model_init(self, n_vocab, n_spks, emb_dim, *args, **kwargs):
        assert (n_spks, emb_dim) == (1, None), "train_round1.py changed: it now passes speakers itself"
        orig_model(self, n_vocab, smap.n_rows, spk_emb_dim, *args, **kwargs)

    def ds_init(self, *args, **kwargs):
        assert kwargs.get("speaker_ids") is None
        orig_ds(self, *args, **(kwargs | {"speaker_ids": smap.index}))

    def collate(self, batch):
        out = orig_collate(self, batch)
        SPK["last"] = out["spk"]
        return out

    GradTTS.__init__, data.TextMelDataset.__init__, data.TextMelBatchCollate.__call__ = model_init, ds_init, collate
    SPK["shift"] = shift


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
    ap.add_argument("--shift-speakers", action="store_true", help="reference, speaker arms: negative control")
    args, overrides = ap.parse_known_args()
    os.environ.pop("MLFLOW_TRACKING_URI", None)
    os.chdir(HERE)

    if args.path == "reference":
        os.environ["GRADTTS_ARM"] = REFERENCE_ARM.get(args.arm, args.arm)
        os.environ["ROUND1_MANIFESTS"] = args.manifests
        install(args.seed if args.reseed else None)
        if args.arm in SPEAKER_ARMS:
            install_speakers(args.manifests, shift=args.shift_speakers)
        else:
            assert not args.shift_speakers, "--shift-speakers needs a speaker arm"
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
            # The reference loop (train_round1.py) takes espeak-ng's stress marks; S2 now trains on A4′ labels
            # (research/26 A4 and A15), so the gate compares through the tests-only espeak_legacy hatch (untracked
            # run). Both sides build the 4-row stress table (params.py round2_s2: n_stress 4, as configs/ since A15).
            overrides = ["+data.stress_labels_source=espeak_legacy", *overrides]
        if args.arm in SPEAKER_ARMS:  # the map of the training manifest, which is also the validation set
            n_spks = manifest_speaker_map(args.manifests).n_rows
            overrides = [f"model.n_spks={n_spks}", "data.val_split=train", *overrides]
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
